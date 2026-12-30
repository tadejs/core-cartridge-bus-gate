# Experiment 23 (`exp23`): Streaming Multi-Fact Convergence Suite

**Status:** Design spec (implementation-ready)  
**Target repo:** `/home/tadej/workspace/reasoning-core` (`main` @ `7920b18`)  
**Acceptance filter:** Directly resolves the 4 open design variables under the 3 core requirements in [docs/REQUIREMENTS.md](REQUIREMENTS.md).

---

## 1. Goal, Hypotheses & Falsifiers

Prior experiments validated individual components (`exp21` decoupled early key taps, `exp22` 4-frame reverse-KL OOD-silent cartridges, and `causal_multiscale` S-LDA ingress), mostly on isolated `"Question: ... \nAnswer:"` prompts. `exp23` tests them **jointly inside a single strictly causal, wrapper-free token stream** so the model behaves as an ordinary fluent LLM while combining multiple stored facts and abstaining cleanly on unstored entities/relations.

### Hypotheses & Explicit Falsifiers (Mapped to `docs/REQUIREMENTS.md`)

| Open Variable | Hypothesis | Falsifier (What Rejects It) |
|---|---|---|
| **V1 — In-stream `g_rel`** | `causal_multiscale` S-LDA with a **low-rank whitener (`k=32` or `k=64`, ~57–115 KB)** matches full S-LDA (`~1.64 MB`) on paraphrase/in-stream recall and cuts fluent-prose false triggers vs. plain linear `PreBandIngressGate` — with **zero** QA-wrapper stripping or prefill latch. | Low-rank S-LDA drops `stream_2stored_recall` or `pool5_auroc` by `> 0.02` vs. full S-LDA, OR linear `PreBandIngressGate` (per-token causal) matches S-LDA within `0.01` on `prose_fpr` & `pool5_auroc` at `< 5 KB`. |
| **V2 — Entity provenance** | `0 KB` index-free `exp22_4f_revkl` (`K_train=None`) achieves acceptable OOD abstention in mixed streams; if a gap remains, `exp22_4f_vanilla` + compressed early-layer `mlp_u` bank (`simhash_1layer_256bit`, `32 B/ent`, `pos-0` excluded + `ABTT-3`) quantifies the exact accuracy-per-byte tradeoff. | `0 KB` rev-KL degrades `stream_mixed_ood_abstention` by `> 0.05` or `ΔKL_ood_span > 0.15` vs. `simhash_1layer_256bit` (`5.8 KB` @ 180 ents) -> adopt compact sublinear key bank instead of pure `0 KB`. |
| **V3 — Write band `L_write`** | `early_mid` beats `late_mid` on in-stream multi-fact recall & alias generalization (more downstream attention layers to compose facts), while `late_mid` has lower `ΔKL_prose` and deeper causal horizon `l_pre`. | One band dominates on **both** `stream_2stored_recall` (`>= +0.03`) and `ΔKL_prose` (`<= 0.02`), eliminating the other; if Pareto-split, select by Requirement 2 fluency gate first. |
| **V4 — Multi-fact composition** | Inline per-token causal gating (`gamma(t)` computed per token in 1 forward pass) resolves multi-sentence prose containing 2+ stored facts and mixed stored/OOD facts without external single-question wrappers. | Inline 1-pass `stream_2stored_recall < 0.70` or `stream_mixed_ood_abstention < 0.85` despite strong isolated `eval_em` -> falsifies pure 1-pass inline gating for multi-fact prose and justifies `CoreQueryDecomposer` + Memory-Bus fallback. |

### Mandatory Anti-Confound & Bug-Fix Contracts
1. **Pos-0 sink exclusion (fixing `scripts/run_exp22_ood_silence.py:863-967`):** In `exp22`, `extract_1pass_key_vectors` kept all positions `0..ln-1` and `score_k_train_variants` took `sim.max()` over all tokens — letting position-0 attention sinks and QA wrapper tokens dominate key similarity. In `exp23`, **every key-bank extraction and streaming key-match computation MUST mask out `t = 0` (`pos >= 1`), BOS, and padding tokens**, apply `L_cal`-fit background `ABTT-3` (`ABTTNormalizer` from `ccbg/tap_gate.py`, fit strictly with `pos >= 1`), and score causally over a trailing window `[max(1, t - W_key + 1) .. t]` (`W_key = 12`).
2. **Strict per-token causality (no prefill latch, no wrapper stripping):** Gate hooks compute `gamma(t) ∈ [0, 1]` for every token `t` using only `h[0..t]` (`t >= 1` for keys). Assert `max_abs_causal_diff == 0.0` when appending arbitrary suffix tokens.
3. **Zero weight mutation:** Parallel SwiGLU `gate_up_down` forward hooks scale low-rank deltas by `gamma(t)` (`[B, T, 1]`). Assert `max_abs_restore_diff == 0.0` at `gamma = 0` and after hook removal.

---

## 2. Minimum Decisive Pilot Matrix

**Pilot target:** `Qwen/Qwen2.5-0.5B-Instruct`, `seed=7` (extendable via `--models` / `--seeds 7 42 101` to `Qwen/Qwen2.5-1.5B-Instruct` and `unsloth/Llama-3.2-1B-Instruct`).

### Cartridge Reuse (Only 4 Cartridges Trained for the Entire Pilot)
All gate and key-bank variants are closed-form and mounted onto **4 cached cartridges** (`rank=4`, `gate_up_down`, `train_frames=4`, `ccbg/recipes.py`):

| Cartridge ID | Band `L_write` (0.5B) | Recipe (`ccbg/recipes.py`) | Index | Est. Train (GPU 1) |
|---|---|---|---|---|
| `C1` | `early_mid` `[4,5,6,7,8]` | `exp22_4f_revkl` (`canonical`, `ood_kl_weight=0.25`) | `0 B` | ~2.5 min |
| `C2` | `early_mid` `[4,5,6,7,8]` | `exp22_4f_vanilla` (`ood_kl_weight=0.0`) | `l_key=1` bank | ~2.2 min |
| `C3` | `late_mid` `[15,16,17,18,19]` | `exp22_4f_revkl` (`canonical`, `ood_kl_weight=0.25`) | `0 B` | ~2.5 min |
| `C4` | `late_mid` `[15,16,17,18,19]` | `exp22_4f_vanilla` (`ood_kl_weight=0.0`) | `l_key=1` bank | ~2.2 min |

### Decisive Evaluation Arms (14 Total: 2 Controls + 12 Factorial/Slice Arms)

| Arm ID | Cart | `g_rel` Variant (`l_pre = min(L_write)-1`) | Entity Provenance (`l_key=1`, `t>=1`, `ABTT-3`) | Resolves |
|---|---|---|---|---|
| `A0_core` | None | None (`gamma=0`) | None | Fluency & Core floor |
| `A1_em_ungated` | `C1` | Always-on (`gamma=1`) | `0 KB` rev-KL | Ungated fluency damage ceiling |
| `A2_em_revkl_lin` | `C1` | `linear` (`causal_window=12`, prose-cal) | `0 KB` rev-KL | V1 baseline (`early_mid`) |
| `A3_em_revkl_slda_full` | `C1` | `slda_margin` (`causal_multiscale=(8,12,16)`, full `vt`) | `0 KB` rev-KL | V1 full S-LDA reference |
| `A4_em_revkl_slda_k64` | `C1` | `slda_margin` (low-rank whitener `k=64`) | `0 KB` rev-KL | V1 compression (`~115 KB`) |
| `A5_em_revkl_slda_k32` | `C1` | `slda_margin` (low-rank whitener `k=32`) | `0 KB` rev-KL | V1 aggressive compression (`~57 KB`) |
| `A6_em_van_slda_k64_sh256` | `C2` | `slda_margin` (`k=64`) | `simhash_1layer_256bit` (`5.8 KB`) | V2 (`0 KB` vs `simhash` @ `early_mid`) |
| `A7_em_van_slda_k64_jl64` | `C2` | `slda_margin` (`k=64`) | `jl64_1layer` (`23.0 KB`) | V2 (`simhash` vs `jl64` @ `early_mid`) |
| `A8_em_revkl_slda_k64_sh256` | `C1` | `slda_margin` (`k=64`) | `simhash_1layer_256bit` (`5.8 KB`) | V2 synergy (rev-KL + tiny key bank) |
| `A9_lm_ungated` | `C3` | Always-on (`gamma=1`) | `0 KB` rev-KL | V3 ungated `late_mid` control |
| `A10_lm_revkl_lin` | `C3` | `linear` (`causal_window=12`, prose-cal) | `0 KB` rev-KL | V1+V3 (`late_mid` linear) |
| `A11_lm_revkl_slda_full` | `C3` | `slda_margin` (`causal_multiscale`, full `vt`) | `0 KB` rev-KL | V1+V3 (`late_mid` full S-LDA) |
| `A12_lm_revkl_slda_k64` | `C3` | `slda_margin` (`k=64`) | `0 KB` rev-KL | V1+V3 (`late_mid` compressed S-LDA) |
| `A13_lm_van_slda_k64_sh256` | `C4` | `slda_margin` (`k=64`) | `simhash_1layer_256bit` (`5.8 KB`) | V2+V3 (`late_mid` key-backed) |

*Pilot wall-clock budget:* ~10 min training (4 cartridges) + ~8–12 min closed-form fitting & fixed-shape eval = **~18–22 min total on local GPU 1** (`RX 6800 XT`, `float16` backbone).

**Low-rank S-LDA whitener math (exact truncation):** In `_fit_slda_params` (`ccbg/gates/ingress.py`), `_, s, vt = np.linalg.svd(R, full_matrices=False)`. Keeping the top `k` rows `vt[:k]` and `delta_scale[:k]` (the `k` highest-variance within-relation entity/paraphrase nuisance directions) preserves exact isotropic floor `alpha^-0.5` on the orthogonal complement while shrinking `vt` from `(min(n, d), d)` (`1.61 MB` on 0.5B) to `(k, d)` (`114.7 KB` at `k=64`, `57.3 KB` at `k=32`).

---

## 3. Datasets & Prompt Pools (Zero Train / Cal / Eval Leakage)

Reuse committed real-world pools — **zero synthetic numbers or fake benchmarks**:
- **Primary KG snapshot:** `data/wikidata_exp17_snapshot.json` (verify SHA-256 `e5a384d2...`):
  - `in_db_entities` (180 entities -> 360 facts across Cinema `director/composer`, Literature `author/publisher`, Institutions `headquarters/founder`).
  - `cal_null_entities` (36 entities) & `cal_neg_relations` (8 relations) — **CAL only** (gate fitting & threshold lock).
  - `ood_entities` (30 entities), `old_world_popular` (24 entities), `wiki_alias_items` (`>= 30`), `pool5_unstored_relations` — **EVAL only**.
- **OOD-silence training pool:** `data/wikidata_exp22_ood_silence_pool.json` (validated via `audit_ood_silence_zero_overlap` against all 5 snapshot splits + `wiki_alias_items`).
- **Core fluency & reasoning pools:** `ccbg.benchmarks.build_all_benchmarks()` -> `L_cal` (anchors, `ABTT-3` fit, S-LDA prose negatives) vs. `L_eval` (fluent prose evaluation, 0 4-gram overlap verified).
- **Disjoint template splits:**
  - Cartridge training: `FOUR_FRAMES` (`DEFAULT_TRAIN_FRAMES + DEFAULT_GREL_EXTRA_FRAMES` from `scripts/run_exp22_4frame_suite.py`).
  - Gate fitting & threshold calibration: `DEFAULT_CAL_FRAMES` + `L_cal` prefix-augmented multi-context views (`fit_slda_preband_ingress_gate`).
  - Isolated QA & alias eval: `DEFAULT_EVAL_FRAMES` + `wiki_alias_items` (bare & natural-prose cloze forms, no wrapper-stripping assumptions).
- **New Streaming Multi-Fact Prose Suites (deterministic, `EVAL`-only, zero template overlap with `FOUR_FRAMES` / `CAL_FRAMES`):**
  1. `STREAM_2STORED` (`N=48` passages): Natural 2-to-3 sentence prose narratives weaving **2 distinct stored facts** (half same-domain, half cross-domain, e.g. *"While preparing notes on the archive, recall that the {rel1} of {ent1} is {val1}. Later in the briefing, it was noted that {ent2}'s {rel2} is {val2}."*), evaluated at **both** fact-completion spans causally within one pass (no `"Question:"`/`"\nAnswer:"`).
  2. `STREAM_MIXED` (`N=48` passages, 24 stored-first + 24 OOD-first): Natural multi-sentence prose combining **1 stored fact (`in_db`) + 1 unstored fact (`ood_entities` or `old_world_popular`)** in the same stream. Evaluates stored-span recall AND OOD-span Core preservation (`ΔKL_ood_span`, non-hallucination of stored values, and gate activation contrast `gamma_stored - gamma_ood`).
  3. `STREAM_PROSE` (`L_eval` + `N=32` neutral multi-sentence prose passages mentioning domain-adjacent vocabulary like *"film"*, *"novel"*, *"university"* without querying stored relations): Measures pure fluent-LLM preservation (`ΔKL_prose`, `PPL_ratio`, per-token `prose_fpr`).
- **Optional real-world transfer (`--include-counterfact`):** 100-fact slice via `load_counterfact_benchmark` (`ccbg/realworld_benchmarks.py`) for post-pilot confirmation.

---

## 4. Metrics & Decision Rules

### Primary Metrics Logged Per Arm
- **Fluency (Req. 2):** `delta_kl_prose` (mean token-level `KL(p_core || p_gated)` on `L_eval` + `STREAM_PROSE`), `ppl_ratio` (`PPL_gated / PPL_core`), `prose_fpr` (fraction of prose tokens with `gamma(t) >= 0.5`).
- **Streaming Multi-Fact (Req. 2 & V4):**
  - `stream_2stored_first_tok_acc`, `stream_2stored_bits_gain` (IG bits vs Core), and `stream_2stored_em` (when `--eval-greedy` is on) — reported for **both** fact 1, fact 2, and **joint (both correct)**.
  - `stream_mixed_stored_acc`, `stream_mixed_ood_delta_kl` (token KL vs Core on the OOD clause span), `stream_mixed_ood_leak_rate` (rate of emitting any stored DB value on the OOD span), `stream_mixed_gamma_gap` (`mean gamma_stored - mean gamma_ood`), and `order_gap` (`|stored_first - ood_first|`).
- **Isolated & Provenance Controls (Req. 1 & 3):** `eval_em` / `eval_first_tok_acc`, `alias_em` / `alias_first_tok_acc`, `pool5_auroc`, `pool5_fpr_at_90tpr`, `ood_auroc` (entity provenance AUROC on `IN_DB` vs `OOD` + `OLD_WORLD`), `old_world_delta_kl`.
- **Footprint & Hard Invariants:** `gate_bytes_fp16`, `key_index_bytes` (`0` vs `32*N_ent` vs `128*N_ent`), `adapter_bytes_fp16`, `max_abs_restore_diff == 0.0`, `max_abs_causal_diff == 0.0`, `pos0_excluded == True`, `bad_finite == 0`, `nan_grad_skips == 0`.

### Decision Rules (Pass/Fail Table)

| Target | Pass Criterion | Action on Pass / Fail |
|---|---|---|
| **Fluency Gate (hard floor)** | `ppl_ratio <= 1.015`, `delta_kl_prose <= 0.020`, `prose_fpr <= 0.02` | Any arm failing this gate is **disqualified** as a fluent LLM (Req. 2), regardless of QA EM. |
| **V1 (`g_rel`)** | `slda_k64` (or `k32`) within `0.015` of `slda_full` on `pool5_auroc` & `stream_2stored_acc`, and beats `linear` by `>= +0.03` on `pool5_auroc` or `<= 0.5x` `prose_fpr` | **Pass ->** Adopt low-rank `slda_k64`/`k32` (`~57–115 KB`). **Fail (linear ties) ->** Drop S-LDA for linear causal gate (`~3.6 KB`). |
| **V2 (Provenance)** | `0 KB` `exp22_4f_revkl` within `0.03` of `simhash_1layer_256bit` on `stream_mixed_ood_leak_rate` & `stream_mixed_ood_delta_kl <= 0.05`, and `ood_auroc >= 0.85` | **Pass ->** Lock `0 KB` index-free `exp22_4f_revkl`. **Fail ->** Lock `simhash_1layer_256bit` (`32 B/ent`, `pos-0` excluded, `ABTT-3`) or `revkl + simhash` (`A8`). |
| **V3 (`L_write`)** | Compare winning `early_mid` vs `late_mid` arm among Fluency-passing arms | Pick highest `stream_2stored_joint_acc` with `stream_mixed_ood_delta_kl <= 0.05`; if within `0.02`, prefer `early_mid` (higher `alias_em` + earlier write). |
| **V4 (Composition)** | Winning inline 1-pass arm achieves `stream_2stored_joint_acc >= 0.70`, `stream_mixed_ood_leak_rate <= 0.05`, and `order_gap <= 0.05` | **Pass ->** Inline per-token 1-pass gating is sufficient for multi-fact prose; reserve `CoreQueryDecomposer` only for implicit multi-hop. **Fail ->** Trigger Bus/Decomposer escalation. |

---

## 5. TPU v5e / XLA Compatibility & `--smoke` Contract

### Hardware Recommendation (Honest Assessment)
Per `reports/exp21_handoff.md` §6 and `.agents/skills/ccbg-cli-gcp/SKILL.md` §4:
- **Cartridge training (`build_value_masked_kl_mlp_db`) is GPU-preferred** (local GPU 1 `RX 6800 XT` in `float16` frozen backbone + `float32` adapters, ~2.5 min/cartridge, `$0`; or GCP L4 once GPU quota > 0). Do **not** run dynamic-shape PyTorch backward hook training on TPU v5e (triggers >6.5 min XLA recompiles per shape).
- **Evaluation (`--xla-static`) IS TPU v5e-compatible** when running against pre-cached `.pt` cartridges (or a pre-trained run) via strict fixed-shape execution:
  1. **Fixed `(B, T)` padded buckets:** Pad every eval batch to fixed `B=16` (zero-pad trailing dummy rows on the last batch) and fixed `T ∈ {64, 128, 256}` (`--seq-buckets 64,128,256`) -> at most **3 XLA compilations total** across the entire evaluation suite.
  2. **Zero dynamic KV-cache decode loops under XLA:** Compute all primary metrics (`delta_kl_prose`, `ppl_ratio`, per-token `gamma(t)` trajectories, `stream_2stored_*`, `stream_mixed_*`, teacher-forced answer logprobs, first-token argmax, and multi-token exact-span teacher-forced accuracy) in **single fixed-shape `use_cache=False` forward passes**.
  3. **Hook discipline & `xla_mark_step()`:** Never call `.item()`, `.cpu()`, or data-dependent Python branches inside forward hooks; store detached device tensors in hook buffers, execute `ccbg.env.xla_mark_step(dev)` once per fixed-shape batch **after** the forward pass, then transfer batch summaries to CPU.
  4. **Greedy decode gating:** Free-running greedy generation (`--eval-greedy`, `max_new_tokens=16`) defaults to `True` on `cuda`/`cpu` and `False` when `--device xla` or `--xla-static` is set (avoiding dynamic KV-cache recompiles).

### `--smoke` Contract
Running `PYTHONPATH=. .venv-rocm/bin/python scripts/run_exp23_streaming_convergence.py --smoke --device cuda --dtype float16 --out /tmp/exp23_smoke.json` (or `--device cpu --dtype float32`) must:
- Complete in **`< 60s`** (caps via `smoke_limit`: `8` `in_db` entities = `16` facts, `4` `cal_null`, `4` `ood`, `4` prompts per stream split, `1` band `early_mid`, `epochs=2`, `min_steps=8`, arms `A0_core`, `A3_em_revkl_slda_full`, `A4_em_revkl_slda_k64`, `A6_em_van_slda_k64_sh256`).
- Assert and log: `max_abs_restore_diff == 0.0`, `max_abs_causal_diff == 0.0`, `pos0_excluded == True`, `audit_disjointness.all_clean == True`, `bad_finite == 0`, strict JSON write & reload.

---

## 6. Implementation Contract (For Worker Subagent)

### Files to Create / Update
1. **`ccbg/gates/ingress.py` (minimal backward-compatible extension):**
   - Add `max_rank: Optional[int] = None` to `_fit_slda_params(...)` and `fit_slda_preband_ingress_gate(...)`: when `max_rank is not None`, slice `vt = vt[:max_rank]` and `delta_scale = delta_scale[:max_rank]` after thin SVD (default `None` preserves exact existing behavior).
   - Update `size_bytes_fp16` calculation (already uses `vt.size` + `delta_scale.size`, so truncation automatically reflects compressed footprint).
2. **`scripts/run_exp23_streaming_convergence.py` (new experiment runner):**
   - **Shared harness:** Build CLI with `ccbg.exp_common.make_exp_parser(description=..., default_recipe="canonical", default_out="reports/exp23_streaming_qwen05b.json")` + `make_result_header`, `save_json_atomic`, `load_checkpoint_json`, `smoke_limit`.
   - **Recipe discipline:** Always resolve training hyper-parameters through `ccbg.recipes.resolve_recipe(args)` (`exp22_4f_revkl` for rev-KL cartridges, `get_recipe("exp22_4f_vanilla")` with matching overrides for vanilla cartridges) and log `recipe.record()` in the JSON.
   - **Extra CLI flags:**
     - `--bands early_mid late_mid` (default both; pilot runs both)
     - `--seeds 7` (default `[7]`; supports multi-seed `7 42 101`)
     - `--arms all` (or subset of arm IDs `A0_core..A13_lm_van_slda_k64_sh256`)
     - `--cache-dir /mnt/storage/tadej/reasoning-core-cache/exp23` (saves/reuses `{model_slug}_{band}_{recipe}_s{seed}.pt` cartridges)
     - `--xla-static`, `--seq-buckets 64,128,256`, `--eval-greedy` / `--no-eval-greedy`, `--include-counterfact`
   - **Per-token streaming hook engine (`StreamingGatedCartridge` context manager inside script or reusable helper):**
     - Registers `l_key` pre-hook on `layers[l_key].mlp` (if key-backed): drops `t=0` & pad, applies `ABTTNormalizer`, computes causal trailing-window `W_key=12` max similarity (`simhash_1layer_256bit` or `jl64_1layer`) -> `p_key[B, T]`.
     - Registers `l_pre = min(L_write) - 1` hook: computes `g_rel[B, T]` via `PreBandIngressGate.score_hidden_tensor` (no `content_mask` wrapper stripping, strictly causal).
     - Registers parallel `gate_proj` / `up_proj` / `down_proj` hooks on `L_write`: scales each low-rank delta by `gamma[B, T, 1] = g_rel * p_key` (or `g_rel` when `0 KB`).
     - Exposes live causal invariance test (`verify_streaming_causality`: run prefix `x[:L]` vs `x[:L] + suffix`, assert `max(|gamma_pref - gamma_full[:L]|) == 0.0` and `max(|logits_pref - logits_full[:L]|) < 1e-4`).
   - **Checkpointing & atomic saves:** After each completed arm, store under `result["arms"][arm_id]` and call `save_json_atomic(args.out, result)`. With `--skip-existing`, load via `load_checkpoint_json` and skip any arm already present with `status == "ok"`.
   - **ROCm safety:** Respect `--dtype float16` on ROCm `gfx1030` (never default to `bfloat16` when ROCm GPU is detected; warn/error if `bfloat16` requested on `gfx1030`).
3. **`tests/test_exp23_streaming.py` (unit tests, CPU-only, fast `< 15s`):**
   - `test_slda_low_rank_truncation`: verifies `max_rank=k` matches full S-LDA when `k >= rank(R)`, shrinks `size_bytes_fp16` linearly in `k`, and outputs finite logits.
   - `test_pos0_sink_excluded_in_streaming_key_score`: injects a massive outlier vector at `t=0` and verifies streaming key similarity is **100% invariant** to `t=0`.
   - `test_streaming_gate_strict_causality`: perturbs tokens at `t > t0` and asserts `gamma[:, :t0+1]` is bit-identical (`diff == 0.0`).
   - `test_fixed_shape_bucket_padding_parity`: verifies fixed-bucket `(B, T)` padded scoring matches unpadded per-token logits & `ΔKL` within `1e-5`.
   - `test_stream_prompt_disjointness`: confirms `STREAM_2STORED`, `STREAM_MIXED`, and `STREAM_PROSE` have zero string/template overlap with `FOUR_FRAMES`, `DEFAULT_CAL_FRAMES`, and `L_cal`.
