# Experiment 33 Handover — Learned Semantic Clause Reset (Zero Punctuation Heuristics)

**Date:** 2027-01-01  
**Status:** Ready to run (fresh session)  
**Priority:** High — directly unblocks raw `exp23c` `v4_pass=True` without brittle punctuation/regex rules  
**Repo:** `/home/tadej/workspace/reasoning-core`

---

## 1. Core Principle & Motivation

**Design constraint (explicit):** Do **not** detect clause/sentence boundaries via hardcoded punctuation tables, regexes, or delimiter scanning (e.g., `.`, `?`, `!`, `\n`, or special-casing `,` for `ent_first`). The frozen pretrained Core *already* understands language—abbreviations (`Dr.`, `U.S.`), run-on text, code, nested clauses, and topic shifts. Reuse that internal representation rather than bolting a brittle rule engine onto the gate.

Two independent experiments proved that **gate locality** is the real bottleneck in streaming/multi-clause CCBG—not the cartridge, not the rank, and not GDN recurrent state:

1. **`exp26` Part 1b (`Qwen/Qwen3.5-0.8B`, `float32`, `N=48` facts):**
   - With `clause_window=False` (mean-pooling `142/146` tokens including a 128-token distractor prefix), `mlp_u` `s_key` collapsed to **`0.4193`** AUROC (`p=128` in vs OOD).
   - Restricting readout to the active clause (`clause_window=True`, `13/146` tokens) rescued `mlp_u` (`L0`) to **`0.9939`** OOD / **`0.9779`** OLD (`FPR@90=0.0000`) and `g_rel` (`L1`) `pool5_auroc` to **`0.7595`**.
   - Evidence: [reports/exp26_latentport_lptune_ccbg_report.md](../reports/exp26_latentport_lptune_ccbg_report.md), [reports/exp26_latentport_lptune_ccbg.json](../reports/exp26_latentport_lptune_ccbg.json).
2. **`exp23c` (`Qwen/Qwen2.5-0.5B-Instruct`, `float32`, `seed=7`, `C1_lm_revkl_aug_r4`):**
   - All 3 `exp23b` training bugs were fixed (`eval_em=0.9139`, `2s_j_1t=0.9375`, `mx_acc=0.9792`, `order_gap=0.0417`, `ppl_x=1.0000`, `0.0000` leak/FPR).
   - Raw `v4_pass=False` fired **solely** because `stream_mixed_ood_delta_kl = 0.10037 > 0.05`.
   - Forensic audit proved **92.6%** of that KL is gate-window spillover from Clause 1 across the boundary into Clause 2 offsets `[0..6]` in `22/24` `stored_first` passages (`ood_first` KL = `0.00000`; `stored_first` KL drops `0.19861 → 0.01469` and overall `mx_ood_dKL` drops `0.09930 → 0.00735`, **`13.5×`**, clean **6/6 PASS** when `gamma` is clamped at Clause 2).
   - Evidence: [reports/exp23c_handoff.md](../reports/exp23c_handoff.md), [reports/exp23c_streaming_qwen05b.json](../reports/exp23c_streaming_qwen05b.json).

---

## 2. Current Brittle Code to Replace

| File | Current Mechanism | Why It Breaks / Leaks |
|---|---|---|
| [ccbg/tap_gate.py](../ccbg/tap_gate.py#L295-L380) | `build_content_token_mask(..., clause_window=True)` | Hardcoded delimiter scan (explicitly excludes `,` for `ent_first`); brittle on `Dr.`, `U.S.`, run-ons, unpunctuated chat, code. |
| [ccbg/gates/ingress.py](../ccbg/gates/ingress.py#L33-L65) | `PreBandIngressGate` (`causal_window`, `causal_multiscale=(8,12,16)`, `causal_ema`) | Fixed uniform decay / window; cannot flush stale Clause-1 evidence when a new clause begins. |
| [ccbg/gates/keymatch.py](../ccbg/gates/keymatch.py#L50-L75) | `KeyMatchCausalGate.score_key_tensor` (`F.max_pool1d` over `causal_window=24`) | Fixed `W=24` max-pool holds `q_key ≈ 1.0` across clause boundaries until 24 tokens elapse (direct source of `exp23c` `gamma==1` spillover into `C2`!). |

---

## 3. Proposed Architecture (Zero Punctuation Rules, 100% Causal)

### A. Learned Semantic Reset Gate for `PreBandIngressGate` / `g_rel` (`d + 1` floats, ~`4 KB`)
Replace the fixed-$\alpha$ `causal_ema` recurrence with a tiny scalar forget/reset gate driven directly by the frozen Core's residual state $h_t$:
$$r_t = \sigma(w_r^\top h_t + b_r), \qquad \bar{h}_t = (1 - r_t)\,\bar{h}_{t-1} + r_t\,h_t$$
- **Strictly causal & 1-pass:** single dot product per token; zero tokenizer/regex/punctuation logic.
- **Semantic, not syntactic:** $h_t$ already separates genuine discourse/topic breaks from `"Dr."`, `"e.g."`, or commas inside `ent_first` phrases.
- **End-to-end differentiable:** Train `(w_r, b_r)` directly against the existing gate binary cross-entropy loss on concatenated `[distractor | query]` and `[stored_clause | ood_clause]` streams (no boundary labels required—optional auxiliary comparison against a self-supervised break-label probe is fine as a diagnostic upper bound, not as the shipping mechanism).
- **Variant to ablate:** Compare scalar reset `r_t` (shared across channels) vs low-rank/temperature-sharpened reset (only if scalar underfits). Keep `pos=0` sink excluded identically to existing gates.

### B. Reset-Aware Key Matching for `s_key` / `KeyMatchCausalGate`
For `s_key`, **avoid mean-pooling over long context entirely** (which caused `exp26` Part 1's `0.9983 → 0.4193` drop):
- **Primary (`exp26` Part 1b):** Score per-token cosine similarity $c_t = \max_j \langle \hat{u}_t, \hat{k}_j \rangle$ (as `KeyMatchCausalGate` already does), optionally with a causal soft-max / `logsumexp` decay so unrelated distractor tokens cannot dilute a real entity match.
- **Secondary (`exp23c` spillover):** Replace the hard `F.max_pool1d(kernel_size=24)` in `KeyMatchCausalGate.score_key_tensor` with a **reset-gated running max / decaying memory** driven by the *same* learned semantic reset $r_t$ (so no duplicate parameters):
  $$m_t = \max\!\big(c_t,\; (1 - r_t)\,m_{t-1}\big) \quad \text{or soft EMA version} \quad m_t = (1 - r_t)\,\lambda m_{t-1} + r_t\,c_t$$
  When a new clause starts ($r_t \to 1$), stale Clause-1 key hits are flushed immediately without waiting 24 tokens or scanning for `.` / `?` / `!`.

### C. Optional Diagnostic Baseline (Do NOT Ship Unless Needed)
- **Frozen Core attention-weighted pooling** (`attn_mean` / `attn_topm`, `pos=0` masked): $\bar{h}_t = \sum_{j=1}^{t} \tilde{\alpha}_{t,j} h_j$. Useful purely as a zero-training reference to check whether the Core's own early/mid attention already isolates the active clause; note it adds attention-weight extraction overhead compared to Option A (which works transparently with `sdpa` / flash attention).

---

## 4. Fast Execution Plan

### Phase 0 — Cached-Activation Probe (`< 2–5 min`, CPU or idle GPU, zero cartridge retraining)
1. **Benchmark 1 (`exp26` distractor robustness, `Qwen3.5-0.8B` or `Qwen2.5-0.5B`):**
   - Compare:
     - `unmasked_mean` (negative control — replicates `exp26` Part 1 `0.4193`)
     - `hard_delimiter_cw` (upper-bound heuristic — `exp26` Part 1b `0.9939`)
     - `fixed_causal_ema` / `fixed_window` (current baseline)
     - `learned_reset_r_t` (`d+1` params, trained end-to-end on synthetic concatenated `[distractor | query]` streams with **zero** boundary labels)
     - `per_token_key_decay` / `reset_max` for `s_key`
2. **Benchmark 2 (`exp23c` mixed-stream spillover, `Qwen2.5-0.5B-Instruct`, cached `C1c`):**
   - Reuse the `C1c` cartridge and `exp23c` eval harness (`scripts/run_exp23c_streaming_v4_gate.py`) with **zero cartridge retraining**.
   - Evaluate `stored_first` vs `ood_first` on:
     - `current_fixed_window` (baseline: `mx_ood_dKL ≈ 0.1004`, `v4_pass=False`)
     - `clamp_c2_gamma0` (oracle upper bound: `mx_ood_dKL ≈ 0.00735`, 6/6 PASS)
     - `learned_reset_r_t` (shared across `slda_k32` + `simhash` / `KeyMatchCausalGate`)
3. **Adversarial Punctuation-Trap Eval (mandatory!):**
   - Include prompts with **misleading delimiters** (`"Dr. Smith asked about..."`, `"U.S. policy on..."`, `"v2.1 release..."`), **no trailing/inter-clause punctuation** (run-on chat/transcript style), and **comma-containing `ent_first` phrases**.
   - Show explicitly that `learned_reset_r_t` beats `hard_delimiter_cw` on these traps while matching it on standard punctuated streams.
   - Check `r_t` trace inspection (does `r_t` actually spike at semantic clause transitions and stay low on `Dr.` / `U.S.`?).

### Phase 1 — Promotion Criteria (Go / No-Go)
- **`exp26` distractor (`p=128`):** `learned_reset_r_t` (+ per-token `s_key`) achieves **`>= 0.98`** `s_key` AUROC (`FPR@90 <= 0.01`) and matches/beats `hard_delimiter_cw` on `g_rel` `pool5`.
- **`exp23c` streaming (`C1c`, zero retraining):**
  - `mx_ood_dKL <= 0.05` (target `<= 0.02`, approaching oracle `0.00735`) → **flips raw `v4_pass=True` with zero regex/punctuation rules**.
  - Keeps `mx_st1 >= 0.95`, `mx_ood1 >= 0.90`, `order_gap <= 0.05`, `prose_fpr == 0.0000`, `leak == 0.0000 / 0.0000`, `restore_diff == 0.0`, `causal_diff == 0.0`.
- **Punctuation traps:** Clearly outperforms hardcoded delimiter splitting (`hard_delimiter_cw`).
- **If PASS:** Add `learned_reset` pooling option to [ccbg/gates/ingress.py](../ccbg/gates/ingress.py) and [ccbg/gates/keymatch.py](../ccbg/gates/keymatch.py), add unit tests (strict causality, `pos=0` skip, `restore_diff == 0.0`, `r_t` invariance to future tokens), and proceed to `exp23c`'s 3-model × 3-seed confirmation (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Llama-3.2-1B`).
- **If `r_t` alone fails to match oracle spillover:** Check whether failure is (a) insufficient training stream diversity (add multi-topic/multi-entity transitions without punctuation labels) or (b) `L_latch` ambiguity inside stored multi-token value spans (compare a 1-scalar `r_t` at the `slda`/`keymatch` tap vs two separate scalars).

---

## 5. Hard Constraints & Hygiene
- **Never** hardcode punctuation sets, regex splitters, or token-ID delimiter lists in the gate mechanism itself.
- **Strictly causal:** `r_t` and `bar_h_t` at step `t` must depend only on `h_{1..t}` (enforce `max_abs_causal_diff == 0.0` in tests).
- **Local compute rules:** Queue heavy runs (>30s or GPU) via `pq` (`compute-pueue`); ROCm `gfx1030` **no `bfloat16`**, **no `expandable_segments:True`**, use `.venv/bin/python`, prepend `PYTHONPATH=.`.
- **Reversibility:** `restore_diff == 0.0` when unmounted.
- **Paper/docs alignment:** Follow `exp26` / `arXiv:2609.25053` hygiene (`bad_finite=0`, disjoint train/eval splits, honest reporting of any failed gate, paired CIs where applicable).

---

## 6. Copy-Paste Starter Prompt for Fresh Session

```text
Read docs/exp33_learned_semantic_clause_reset_handover.md and reports/exp23c_handoff.md.
Run Phase 0 of exp33: implement and benchmark a strictly causal, zero-punctuation-heuristic
learned scalar semantic reset gate r_t = sigmoid(w_r^T h_t + b_r) (d+1 params) + reset-aware
per-token key matching (no mean-pooling of s_key, no hardcoded W=24 max-pool bleed).
Compare unmasked_mean, fixed_window, hard_delimiter_cw (reference only), and learned_reset_r_t
on (1) exp26 p=128 distractor prompts, (2) exp23c cached C1c stored_first/ood_first mixed stream,
and (3) adversarial punctuation-trap prompts (Dr./U.S., unpunctuated run-ons, comma ent_first).
Do NOT ship any punctuation/regex boundary rules. Verify causality (diff==0.0), pos0 skip,
restore_diff==0.0, and report go/no-go against the Phase 1 gates.
```
