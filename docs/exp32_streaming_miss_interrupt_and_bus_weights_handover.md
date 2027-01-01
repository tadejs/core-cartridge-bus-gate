# Experiment 32 Handover — Regex-Free Streaming `MISS` Interrupt, Weight-Folded `MISS`-Cartridge & Missing Experiments Audit

**Date:** 2027-01-01  
**Status:** Ready to execute (design & gap audit complete; not yet implemented or run)  
**Numbering note:** `exp24`–`exp29` are active/completed, and `exp30`–`exp31` are handed over. Treat `exp32` as provisional — run `ls -1 scripts/run_exp*.py` before creating new scripts.  
**Upstream Baselines & Constraints:**
- Locked streaming winner: [reports/exp23c_handoff.md](../reports/exp23c_handoff.md) (`C1_lm_revkl_aug_r4`, `late_mid [15..19]`, `r=4`, `slda_k32@l3 + sh256@l1`, binary gate, `770.0 KB` total)
- Bus / abstention baseline: [docs/13_lab_report_07_transparent_abstention_bus.md](13_lab_report_07_transparent_abstention_bus.md) (`exp15`, `Option A` / `Option D`, 6 models)
- Multi-hop decomposer baseline: [reports/exp18_handoff.md](../reports/exp18_handoff.md) (`exp18`, `MQuAKE-CF`)
- Single-pass composition ablation: `reports/exp12_eliminate_cot_bus_*.json` (6 models)
- Architectural filter: [docs/REQUIREMENTS.md](REQUIREMENTS.md) (no `O(N_ent)` index, normal fluent LLM without single-question wrappers, paraphrase-invariant `g_rel`)

---

## 1. Motivation: The Split Between `exp23c` and the `MemoryBus`

Right now the codebase has **two disconnected halves**, and neither satisfies both streaming fluency (regex-free) and real-world closed-world safety simultaneously:

| Component / Path | Hidden-State Access | Control Flow | Handles `HIT` | Handles `MISS` (closed-world) | Handles Implicit Multi-Hop | Meets `REQUIREMENTS.md` #2 (no regex / fluent LLM)? |
|---|---|---|---|---|---|---|
| **`exp23c`** (`StreamingGatedCartridge` in [run_exp23_streaming_convergence.py](../scripts/run_exp23_streaming_convergence.py#L868-L915)) | `l_key=1` `sh256` (`p_key`), `l_rel=3` `slda_k32` (`g_rel`) | Fully in-model binary gate `γ = (g_rel ≥ 0.5) ∧ (p_key ≥ 0.5)` | **Yes** (`eval_em=0.914`, `2s_j_1t=0.938`, `mx_acc=0.979`) | **No** — silently drops `γ=0` (Core confabulation unmeasured!) | Untested (CoT-as-implicit-Bus enabled in principle) | **Yes** (pending P0 clause-boundary reset) |
| **`exp15`** (`run_transparent_turn` in [ccbg/bus/steer.py](../ccbg/bus/steer.py#L505-L755)) | `PreBandIngressGate` + `LocalMidBandEgress` | **Regex** `extract_memory_reads()` + pre-pass wrapper + `γ=0` re-generation with `Notes:` / `[Memory Bus]` | Via atomic sub-decode (≤6 tok) | **Yes** (`Option D` `0.625–0.875` vs Option B `0.000–0.333`) | Only via rule-parsed templates | **No** (regex clause splitter + prompt wrapper) |
| **`exp18`** ([ccbg/decomposer.py](../ccbg/decomposer.py#L204-L414)) | Same `exp15` gate inside `lookup_fn` | Few-shot `Subquery:` / `Final:` loop on `γ=0` Core | Via atomic sub-decode | **Yes** (`ood_ab=1.00`, `stop_on_miss=True`) | `2-hop=0.24`, `3-hop=0.00` (`0.5B`) | **No** (external orchestrator loop) |

**Why the Bus still matters:** Bare frozen Cores confabulate **`97.9–100.0%`** on `OOD_SYNTH` and **`83.3–100.0%`** on `Pool 5` (`KNOWN_ENT_UNSTORED_REL`) when silently dropped to `γ = 0` (`exp15`, 6/6 models). Mean-difference steering (`ClauseAbstentionSteerer`, `Option C`) failed behaviorally (`0.000` `CAL_NULL` abstention across `α ∈ {1,2,4,8,12}`).

**Goal of `exp32`:** Eliminate regex clause splitting completely by turning `g_rel=1 ∧ p_key=0` into a **native streaming signal** — and directly pit a **(T1) rare-path token-level `MISS` interrupt** against **(T2) weight-folding the Bus into a dedicated `MISS`-cartridge**, plus test **(T3) CoT-as-implicit-Bus** for multi-hop.

---

## 2. Inventory of Currently Missing Experiments

Everything currently unmeasured across `exp12` / `exp15` / `exp18` / `exp23c` that blocks deciding the final canonical CCBG architecture:

| ID | Missing Experiment / Measurement | Why It Matters | Status |
|---|---|---|---|
| **M1** | **Actual Core confabulation rate on `exp23c` `STREAM_MIXED` & `Pool 5`** | `exp23c` reported `leak=0.0000` (cartridge leak only), NOT whether the untouched Core hallucinates an answer on the OOD clause. | Missing |
| **M2** | **`exp23c` P0 strictly causal sentence-boundary window reset** | Resets `StreamingKeyBank` (`W=16`) and `PreBandIngressGate` (`W=(1,4,8)`) after `.`, `?`, `!`, `\n`. Expected to drop `mx_ood_dKL` `0.10037 → ~0.00735` and flip raw `v4_pass=True` (`6/6`) with **zero retraining**. | Pending (cached `C1c`) |
| **M3** | **`exp23c` P1 causal value-emission latch + per-step `2s_j_em` trace** | `C1` (`0.6875`) trails ungated `C4` (`0.9583`) by `-27.1 pp` on multi-token `2s_j_em` (vs `-4.2 pp` on 1st token). The mid-value gate-drop hypothesis is currently *inferred from parity*, not per-step traced. | Pending (cached `C1c`) |
| **M4** | **Regex-free streaming `MISS` interrupt (`exp23c` gate → `Option D`-style note)** | Bridges `exp23c`'s clean gate to `exp15` Suite 2 (mixed-task `N=24`) & Suite 3 (multi-turn `N=12`, with fixed `_ABSTAIN_REGEX` — see §6). Never tested together. | Missing |
| **M5** | **Weight-folded `MISS`-cartridge (`Δ_MISS`, mutually exclusive with `Δ_HIT`)** | Tests whether the `MISS` half of the Bus can be folded into tiny trainable weights (`0` Python text injection, `0` re-prefill, `0` regexes) — generalizing beyond untuned `Option C` mean-diff steering. | Missing |
| **M6** | **CoT-as-implicit-Bus on implicit multi-hop (`exp12` bridge & `MQuAKE-CF`)** | Now that `exp23c` handles multi-fact inline streaming, an ordinary CoT sentence (*"X's author is [gate→A]. A was born in [gate→B]"*) may replace `CoreQueryDecomposer` without external orchestration. Never benchmarked. | Missing |
| **M7** | **Multi-model × multi-seed confirmation of `exp23c` `C1` + P0/P1 + `MISS`** | `exp23c` is currently **single-model (`Qwen2.5-0.5B`), single-seed (`s7`), `float32` only**. Need `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Llama-3.2-1B` × seeds `{7, 42, 101}`. | Missing |
| **M8** | **Intra-sentence mixed facts & policy-toggle audit (`closed_world` vs `open_world`)** | What happens with *"Compare Varia's league and Zelvar's league"* (no period between entities), and what is the false-interrupt rate on fluent prose and pretrained world facts? | Missing |
| **M9** | **Real-world KG bridge (`exp18` CounterFact/MQuAKE with `exp23c` recipe)** | `exp18` v2 ran before `exp22_4f_revkl` became canonical and before `exp23c`'s 12-frame random-`k` training + decoupled `slda_k32@l3 + sh256@l1`. | Missing |

---

## 3. Target Architectures to Compare (All Regex-Free)

All options share the locked `exp23c` front-end (`slda_k32@l3` + `simhash_1layer_256bit@l1`, `pos0_excluded=True`, `ABTT-3`, P0 sentence-boundary reset, P1 `L_latch`).

> [!WARNING]
> **Critical Causal Timing Hazard (`rel_first` Premature `MISS` Trigger):**  
> In a `rel_first` clause (*"What is the league of Zelvar?"*), `g_rel` turns `1` **before** the entity tokens (`"Zelvar"`) have arrived — so `p_key` is legitimately `0` mid-clause! Firing `MISS` on the first token where `g_rel=1 ∧ p_key=0` will **false-trigger on stored `rel_first` queries**.  
> **Required fix (zero regex):** Evaluate the `MISS` condition strictly at **answer-onset / clause-end boundaries** — specifically when the model is about to generate after a punctuation/turn boundary token (`.`, `?`, `!`, `:`, `\n`, chat turn-end) or a calibrated `clause_state` tracker (reset on boundary tokens, checking `saw_g_rel == 1 and saw_p_key == 0` over the finished clause). Verify `rel_first` stored-fact `MISS` false-positive rate `== 0.000` in unit tests!

### T0 — Baseline (`exp23c` + P0/P1, Silent `γ=0`)
- Same as `exp23c` `C1` + sentence-boundary reset + `L_latch`. Measures the honest ceiling of pure CCG without any `MISS` mechanism.

### T1 — Regex-Free Token-Level `MISS` Interrupt (Minimal Rare-Path Orchestrator)
- Keeps `BYPASS` (`g_rel=0`) and `HIT` (`g_rel=1 ∧ p_key=1`) **100% in-model** (zero Python branching, zero extra tokens, zero re-prefill).
- Only when the **answer-onset boundary check** fires `MISS` (`clause_saw_g_rel=1 ∧ clause_saw_p_key=0 ∧ policy=="closed_world"`):
  - **T1a (inline append):** emit/append a compact inline note before Core resumes (e.g., `"[Note: not in mounted records] "`), keeping `γ_hit=0`. Single KV-cache forward pass after the trap tokens; no regexes, no re-running `extract_memory_reads`.
  - **T1b (KV-rollback + `Notes:` prepend):** matches `exp15` `Option D` text format (`"Notes: not in mounted records.\n"`) strictly triggered by the hidden-state interrupt instead of regexes — isolates formatting effect vs T1a.
- **Pros:** Auditable, zero retraining, trivial `closed_world ↔ open_world` toggle (disable interrupt). **Cons:** Tiny rare-path Python hook on `MISS`; injects visible/ephemeral tokens.

### T2 — Weight-Folded `MISS`-Cartridge (`Δ_MISS`, Zero Text Injection)
- Mount a second tiny reversible parallel SwiGLU `gate_up_down` adapter (`Δ_MISS`, `r=2` or `r=4`, `~345–691 KB` fp16) alongside `Δ_HIT`, keeping **`restore_diff == 0.0`**.
- **Mutually exclusive binary routing** (same single forward pass, zero Python text injection, zero re-prefill):
  - `γ_hit  = 1[g_rel=1 ∧ p_key=1]` (with optional `L_latch`)
  - `γ_miss = 1[closed_world ∧ answer_onset_miss_latch]` (`γ_hit · γ_miss == 0` guaranteed!)
  - Maintain `γ_miss = 1` for a short causal emission window (`L_miss_latch ≈ 8–16` tokens, reset on `.`, `\n`, or `eos`) so the Core finishes emitting its abstention clause without leaking refusal into the *next* task/turn!
- **Training `Δ_MISS` (strictly leak-free):**
  - Positive (`γ_miss=1`) prompts: facts built from **`ood_silence_entities`** (disjoint from `EVAL`) + **`DEFAULT_CAL_NEG_RELATIONS`** (`founder, river, motto, climate, port` — strictly disjoint from `Pool 5` eval predicates `mayor, export, currency, population`), paired with natural-language abstention targets (`"unknown (not in mounted records)."` / `"I do not have information about that."`) plus multi-sentence prefix augmentation (same lesson as `exp23c`!).
  - Anchor/preservation (`γ_miss=0` and `L_cal` prose): reverse-KL preservation against frozen Core so `Δ_MISS` is completely silent outside its gate and does not degrade fluency or `IN_DB` recall.
  - **Ablate write band:** `late_mid [15..19]` (matches `Δ_HIT`, shared hook pass) vs `deep_late` (e.g., `[18..22]` on 24L, where refusal/abstention circuits may sit cleaner).
- **Runtime policy toggle:** `policy="open_world"` simply sets `γ_miss = 0` — zero retraining!
- **Pros:** Literally folds the `MISS` half of the Bus into parameters (`~1.1–1.5 MB` total for `Δ_HIT + Δ_MISS + gate`); zero prompt tokens; zero orchestration. **Cons:** Less explicit/auditable than `Option D` text notes; must prove generalization to unseen `Pool 5` predicates and zero Turn-2 over-refusal in Suite 3!

### T3 — CoT-as-Implicit-Bus (Testing Multi-Hop Bus Elimination)
- Combine `Δ_HIT` + winning `MISS` mechanism (`T1` or `T2`) with **no `CoreQueryDecomposer`**.
- Evaluate 3 prompting styles on `exp12` compositional bridge and `MQuAKE-CF` (2-hop & 3-hop):
  1. Direct (no CoT — reproduces 1-pass ceiling control).
  2. Minimal domain-general CoT instruction (*"State each intermediate fact briefly before giving the final answer."*).
  3. Matched `CoreQueryDecomposer` (`exp18` baseline, upper bound / fallback reference).

---

## 4. Phased Execution Plan

### Phase 0 (`exp32a`, `<5 min` on CPU/GPU1, zero retraining) — Close `M1`–`M3`
Use cached `exp23c_cache/qwen_qwen2_5-0_5b-instruct_late_mid_exp22_4f_revkl_r4_12f_kc1_2_3_5_8_s7.pt` (`C1c`):
1. Implement strictly causal sentence-boundary window reset (resetting `W=16` in `StreamingKeyBank` and `W=(1,4,8)` in `PreBandIngressGate` strictly after `.`, `?`, `!`, `\n`, preserving `max_abs_causal_diff == 0.0` and `max_abs_suffix_gamma_diff == 0.0`).
   - *Repo hygiene note:* Check `git diff ccbg/gates/ingress.py` before editing — another session has local edits there; coordinate or implement the reset in a new helper/subclass first if needed.
2. Add unit tests for causal invariance and boundary reset in `tests/test_exp23_streaming.py`.
3. Re-eval cached `C1c` → verify `stream_mixed_ood_delta_kl ≈ 0.007 <= 0.05` and raw `v4_pass=True` (`6/6`).
4. Per-step trace `STREAM_2STORED` greedy decoding (`C1` vs ungated `C4`) to directly confirm why `2s_j_em` drops `0.9583 → 0.6875`, then sweep causal value-emission latch `L_latch ∈ {0, 2, 3, 4, 6}` (reset on sentence-ending punctuation).
5. Measure **M1**: actual Core confabulation rate (free generation) on `STREAM_MIXED` OOD clause (`N=48`) and `Pool 5` (`N=48`).

### Phase 1 (`exp32b`, zero cartridge retraining) — Close `M4` & `M8`
Compare **T0** (silent `γ=0`), **T1a** (inline `MISS` interrupt), **T1b** (KV-rollback `Notes:` interrupt), and **`exp15` `Option D` (regex baseline)** on `Qwen2.5-0.5B` using cached `C1c`:
- **Benchmarks:**
  - `STREAM_MIXED` (`N=48`, both `stored_first` and `ood_first`, measuring stored accuracy + **Core OOD abstention** + Core confabulation + `ood_dKL`).
  - `exp15` Suite 2 (`N=24` mixed-task: math + stored + OOD / unstored relation; `joint_clean_success_rate`).
  - `exp15` Suite 3 (`N=12` multi-turn: `t1_abst`, `t2_recov`, `t3_reas`, `dialogue_complete`).
  - `Pool 5` (`KNOWN_ENT_UNSTORED_REL`), `OLD_WORLD` (`closed_world` abstain vs `open_world` pass), `L_eval` prose (`ppl_ratio`, `dKL`, `false_interrupt_rate`).
  - **Intra-sentence probe (`M8`):** ≥24 items mixing a stored entity and an OOD entity in the *same* sentence without a period (e.g., *"Compare Varia's league and Zelvar's league."*), honestly measuring whether clause-end trigger needs an intra-sentence entity-change check later.
- **Explicit bug fix:** Patch `_ABSTAIN_REGEX` to cover `"do not have any information"`, `"couldn't find any information"`, `"not aware of any information"`, `"unable to verify"`, plus `"not in mounted records"` — and persist **all** transcripts in JSON (not just `2/12`), eliminating the `exp15` false-negative audit issue.

### Phase 2 (`exp32c`) — Weight-Folded `MISS`-Cartridge (`M5`)
Train `Δ_MISS` on `Qwen2.5-0.5B` (`seed=7`, `float32`, reusing cached `C1c` for `Δ_HIT`):
- Small grid: `rank ∈ {2, 4}` × `band ∈ {late_mid, deep_late}` = 4 fast cartridges (`~5–10 min` each on GPU1).
- Evaluate **jointly mounted `Δ_HIT + Δ_MISS`** on the exact same Phase 1 suite (`STREAM_MIXED`, Suite 2, Suite 3, `Pool 5`, `OLD_WORLD`, `L_eval` prose, `M8` intra-sentence probe), plus:
  - `open_world` toggle check (`γ_miss=0` restores bare Core verbatim, `restore_diff == 0.0`).
  - **Turn-2 over-refusal check** (ensuring `L_miss_latch` resets cleanly before Turn 2 / Clause 2).
  - Footprint & latency table (`total_kb`, `ms/query`, `extra_prefill_tokens`).
- **Optional control:** Compare against `Δ_MISS` trained on *only* `ood_silence_entities` (no `DEFAULT_CAL_NEG_RELATIONS`) to test if relation-negative data is required for `Pool 5`.

### Phase 3 (`exp32d`) — CoT-as-Implicit-Bus (`M6`) & Multi-Model Confirmation (`M7`)
1. Run **T3** on `exp12` compositional bridge and `MQuAKE-CF` (2-hop & 3-hop) comparing Direct vs Minimal-CoT vs `CoreQueryDecomposer` with `Δ_HIT + winner(T1, T2)`.
2. Run full multi-model × multi-seed confirmation of the locked architecture (`C1` + P0 + P1 + winning `MISS` mechanism) on:
   - `Qwen/Qwen2.5-0.5B-Instruct`
   - `Qwen/Qwen2.5-1.5B-Instruct`
   - `meta-llama/Llama-3.2-1B-Instruct` *(check HF access/existing local cache `unsloth/Llama-3.2-1B-Instruct`)*
   - `3` seeds (`7, 42, 101`).
3. *(Optional `M9` follow-up)* Re-run `exp18` CounterFact `N=500` with `exp23c` recipe + winning `MISS` layer to replace pre-`canonical` `exp18` v2 numbers.

---

## 5. Pre-Registered Go / No-Go Gates & Falsifiers

| Decision Gate | GO Criterion | Falsifier / Fallback |
|---|---|---|
| **P0 + P1 (`exp32a`)** | `mx_ood_dKL <= 0.05` (target `~0.007`), `v4_pass == True (6/6)`, `2s_j_em >= 0.85` (up from `0.6875`), `prose_fpr == 0.000`, `max_abs_causal_diff == 0.0` | If `L_latch >= 3` spikes `mx_ood_dKL > 0.05`, cap at `L_latch=2` or trigger latch strictly when next token continues inside the same clause. |
| **Regex-free `MISS` Interrupt (`exp32b`)** | Matches or beats regex `exp15` `Option D` on Suite 2 (`0.5B >= 0.625`) & `STREAM_MIXED` Core abstention `>= 0.90` (stored acc `>= 0.95`), `rel_first` false-`MISS` `== 0.000`, `prose_false_interrupt <= 0.01` | If `rel_first` false-triggers occur, refine boundary detection (never re-introduce entity/relation regexes). |
| **Weight-Folded `Δ_MISS` (`exp32c`)** | Within `5 pp` of T1 on Suite 2 & `STREAM_MIXED` Core abstention (`>= 0.85`), `Pool 5` abstention `>= 0.90`, Suite 3 `t2_recov >= 0.75` (no over-refusal bleed), `ppl_ratio <= 1.01`, `restore_diff == 0.0` | If `Δ_MISS` fails `Pool 5` generalization or over-refuses Turn 2, **ship T1 (rare-path token-level interrupt)** as canonical and treat `MISS` as an explicit control-plane exception. |
| **CoT-as-Implicit-Bus (`exp32d`)** | Minimal-CoT reaches `>= 90%` of `CoreQueryDecomposer` on `exp12` & `MQuAKE` 2-hop/3-hop with lower `ms/query` | Expected split: keep `CoreQueryDecomposer` for `0.5B` if spontaneous CoT lags; drop it at `>= 1.5B` if CoT matches/beats it. |

---

## 6. Guardrails, Leakage Rules & Reuse Checklist

1. **Reuse cached `exp23c` cartridges** (do NOT retrain `C1c` for Phases 0–1):
   - `exp23c_cache/qwen_qwen2_5-0_5b-instruct_late_mid_exp22_4f_revkl_r4_12f_kc1_2_3_5_8_s7.pt` (`C1c`, winner)
   - `exp23c_cache/qwen_qwen2_5-0_5b-instruct_late_mid_exp22_4f_revkl_r8_12f_kc1_2_3_5_8_s7.pt` (`C3c`, optional comparison)
2. **Strict disjointness for `Δ_MISS` training:**
   - Use only `ood_silence_entities` (value-disjoint from stored `EVAL`) and `DEFAULT_CAL_NEG_RELATIONS` (`founder, river, motto, climate, port` in `ccbg/_bus_common.py:34-40`).
   - **Never** train `Δ_MISS` on `Pool 5` eval predicates (`mayor, export, currency, population`) or `exp15` Suite 2/3 entity names (`Zelvar`, `Keldon`, etc.).
3. **Fix `_ABSTAIN_REGEX` & save full transcripts:** Cover `"do not have any information"`, `"couldn't find any information"`, `"not aware of any information"`, `"unable to verify"`, `"not in mounted records"`, and `"unknown"`. Verify by printing sample TP/FP/FN transcripts.
4. **Hard invariants on every run:** `max_abs_restore_diff == 0.0`, `max_abs_causal_diff == 0.0`, `max_abs_suffix_gamma_diff == 0.0`, `pos0_excluded == True`, `bad_finite == 0`, `nan_grad_skips == 0`, `γ_hit · γ_miss == 0` (for T2).
5. **Compute & environment rules:**
   - Interpreter: `PYTHONPATH=. .venv-rocm/bin/python` (do **not** run plain `uv sync`).
   - Queue heavy local jobs (>30s / GPU) through `pq` / `ccbg queue` pinned to GPU 1 (`gpub`, never display GPU 0; **no `bfloat16` on ROCm `gfx1030`** — use `float32` or `float16`).
   - **Concurrent-session hygiene:** Working tree has unrelated dirty files (including `ccbg/gates/ingress.py`, `docs/STATUS.md`, `paper/*`, `exp25`–`exp29`). Always stage explicit paths with `git add <paths>`, verify `git diff --cached --stat`, and never stage `exp23*_cache/`.
   - Start implementation with `python3 -m ccbg status` and `--smoke --device cpu` before queueing GPU 1 runs.
