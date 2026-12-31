# Experiment 25 Handover — Reusable Tap Profiling Protocol & Recent Sub-8B Transfer Validation

**Track:** `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6 (Follow-up to `exp21` / [Lab Report 09](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/docs/15_lab_report_09_decoupled_causal_tap_depths.md))  
**Date:** 2026-12-31  
**Status:** Ready to execute (handover specification; zero runs executed yet)  
**Purpose:**
1. Formalize the **frozen Phase 1 profiling protocol** developed in `exp21` as a reusable diagnostic for any new causal LLM.
2. Validate that the **decoupled causal tap-gate architecture (`DecoupledTapGate`, `k=2–4`)** and **Phase 1 geometry predictions** transfer cleanly to a **recent (<4 months old, Q4 2026) sub-8B open-weight architecture** rather than reflecting quirks of older 2024 models (`Qwen2.5`, `Llama-3.2`, `SmolLM2`).

---

## 1. Reusable Causal Tap Profiling Protocol (Zero Training)

This procedure profiles a frozen `AutoModelForCausalLM` across every layer `l ∈ {0, …, L−1}` before any cartridge training, using strictly disjoint 3-fold `CAL` CV (`CAL_FIT -> CAL_OPT -> CAL_THRESH`).

### 1.1 Runtime Contract (Unchanged Across All Models)
Every selector (`CAL-Select`, `JointTapGate`, `DynamicDepthRouter-Margin`) compiles to the **same single-pass runtime** ([tap_gate.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/tap_gate.py)):
- **Hook site:** Pre-MLP (`layer_mod.mlp` / `mlp_u`) read-only probe, strictly upstream of or coincident with the write band: `max(all taps) <= min(L_write)`.
- **Preprocessing:** Tokenizer-exact `content_mask` (strips `"Question:"` / `"\nAnswer:"` wrappers, handles BOS and padding) + `ABTT-3` background removal + `jl64_fp16` key projection.
- **Hard invariants:** `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `disjoint_cal_audit.all_clean == True`, and live KV-cache (`use_cache=True`) parity `1.000`.
- **Practical default tap count:** **`k = 2–4`** (`JointTapGate-k2` for minimal index overhead, `DynamicDepthRouter-Margin` `k = 4` for zero-collapse robustness across all depths). In `exp21`, `k=4` already saturated at `0.984–0.997` `OOD` AUROC and `0.922–0.980` `Pool5` AUROC across all 11/11 `(model, band)` runs; `k=1` was the only brittle regime.

### 1.2 Diagnostic Metrics Collected per Layer `l`
Implemented in [run_exp21_phase1_atlas.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/scripts/run_exp21_phase1_atlas.py):

| Cluster | Metric | What It Diagnoses |
|---|---|---|
| **K (Entity Key)** | `ent_mean/all_tok` vs. `ABTT-3+cm` vs. `ZCA+cm` AUROC | Separates **wrapper-sink collision** (large gap `ABTT-3+cm − ent_mean`) from clean raw representations |
| **K (Geometry)** | `r_eff(l)` (spectral effective rank), `Aniso(l)` (anisotropy), `LocAcc(l)` | Detects **irreducible late-layer geometric collapse** (the main reason late fixed taps break) |
| **K (Compression)** | `jl64_fp16`, `sign_1bit` AUROC; `AliasAlign(l)` & `CAL_NULL` AUC | Verifies compact key-store fidelity and guards against subword alias collapse |
| **G (Relation Gate)** | `g_rel` `Pool5` AUROC & `IN_DB` pass for `t_last`, `content_mean`, `content_max` | Finds earliest relation-ready layer (`content_mean` typically peaks by `L0–L3`) |
| **G (Template Shift)** | Cross-template drift `Delta_z_tmpl(l)` & Fisher `SNR_{rel/tmpl}(l)` | Identifies deeper `t_last` layers where template invariance is strongest |
| **W (Write Band)** | Post-MLP Jacobian controllability & logit-lens `p_base^(l)(y_orig)` | Maps candidate `early_mid` / `late_mid` / `deep_late` write bands (`L_write`) |

### 1.3 Pre-Decision Rules (Record *Before* Running Phase 2)
Evaluate the late write region (`depth ∈ [0.65, 0.90]`) on the frozen Phase 1 atlas and **commit the prediction to JSON/markdown before training any cartridge**:

| Phase 1 Signature (Late Region `0.65–0.90`) | Predicted Regime | Recommended Default Tap Placement |
|---|---|---|
| `r_eff` preserved (`>= 0.70 × peak r_eff`), `Aniso <= 0.35`, `LocAcc(ab3) >= 0.90`, raw `ent_mean >= 0.90` | **`RANK_PRESERVING`** (like `Llama-3.2-1B`) | Pinned late will be healthy (`min AU >= 0.85`), **but decoupling `k=2–4` will still add a modest precision gain** (`l_key` early, `l_rel` mid/late where `dz` is low). |
| `ABTT-3+cm − ent_mean >= 0.15` **and** (`r_eff < 0.60 × peak r_eff` **or** `LocAcc(ab3) < 0.75`) | **`COLLAPSE_WITH_SINKS`** (like `Qwen2.5-0.5B/1.5B/3B`) | Pinned late will degrade sharply (`min AU < 0.80`). **Unpinning + `k=2–4` multi-tap** will yield a large gain (`>= +0.10` `min(OOD, P5)` AUROC). |
| `ABTT-3+cm − ent_mean >= 0.15`, `r_eff` moderate (`0.50–0.70 × peak`), `LocAcc(ab3) >= 0.80` | **`MIXED_MODERATE`** (like `SmolLM2-1.7B`) | Single-tap discrete `CAL-Select-k1` may be brittle; **`JointTapGate-k2` / `DynamicDepthRouter-Margin` (`k=4`)** is predicted to outperform `k=1` and pinned late. |

---

## 2. Target Architecture Selection (Q4 2026, Sub-8B)

The `exp21` sweep only covered 2024 dense models (`Qwen2.5`, `Llama-3.2`, `SmolLM2`). For `exp25`, select **one primary recent dense model** released within the past 4 months (Sep–Dec 2026) and optionally **one stretch model**:

### Primary Target (Required): `microsoft/Aion-1.0-Instruct-2.3B`
- **Release date:** November 18, 2026 (<2 months old as of 2026-12-31)
- **License:** MIT
- **Architecture:** **2.29B dense** (tied embeddings), **28 layers**, `d = 2048`, `mlp = 8192` (SiLU), GQA `24Q / 8KV` (`head_dim = 128`), 32K context
- **Why it is an ideal validation test:**
  1. **Brand-new family & training recipe** (Microsoft Windows Applied Sciences Group), unrelated to Qwen2.5, Llama-3.2, or SmolLM2.
  2. **Hybrid attention pattern:** 21 **sliding-window** layers (`W = 2048`) + 7 **full-attention** layers (with YaRN/RoPE) — tests whether attention-type heterogeneity creates step changes in `r_eff`, `LocAcc`, or `g_rel`!
  3. **Standard non-looped causal decoder** — our `0..l0` layer tap indices map 1-to-1 with zero ambiguity.
  4. **Fits easily** in GPU 1 (`RX 6800 XT`, 16 GB VRAM) at `fp16` (~4.6 GB weights) and also runs reasonably on CPU `fp32` if `gfx1030` hits a kernel issue.

### Stretch Target (Optional, After Primary Completes): `Nanbeige/Nanbeige4.3-3B`
- **Release date:** December 2026
- **Architecture:** ~4B dense total (~3B non-embedding), **looped transformer** with toggleable thinking mode (`enable_thinking=False` for short QA benchmark parity).
- **Why optional:** Looped layers introduce weight-tied depth reuse, which tests whether `DecoupledTapGate` hooks should index *physical modules* vs. *logical pass steps*. Do **not** mix this into the primary `Aion-1.0` run.

*(Explicitly out of scope for `exp25`: `thinkingmachines/Inkling-2-Mini`, Nov 20, 2026 — 26.4B total / 3.4B active MoE looped transformer; too large/complex for a clean dense transfer check.)*

---

## 3. Pre-Registered Hypotheses & Success Criteria

Lock these hypotheses **before** running Phase 2 on `microsoft/Aion-1.0-Instruct-2.3B`:

1. **H1 (Diagnostic Transfer):** Phase 1 completes with `bad_finite == 0` and assigns `Aion-1.0-Instruct-2.3B` unambiguously to one of the three regimes in §1.3 (`RANK_PRESERVING`, `COLLAPSE_WITH_SINKS`, or `MIXED_MODERATE`). **Also check:** whether full-attention layers differ systematically from sliding-window layers in `r_eff`, `Aniso`, `LocAcc`, or `g_rel` `dz`.
2. **H2 (Prediction Accuracy):** The Phase 1 regime prediction matches the observed Phase 2 `Pinned-Upgraded-1Pass` health and the size of the `k=2–4` decoupling gain (bootstrap 95% CI, `n_boot = 10,000`):
   - `RANK_PRESERVING` → `Pinned-Upgraded-1Pass` `min(OOD, P5) >= 0.85`, decoupling Δ positive or non-inferior (`Δ >= 0.00`).
   - `COLLAPSE_WITH_SINKS` → `Pinned-Upgraded-1Pass` degrades late (`min(OOD, P5) < 0.82`), `k=2–4` gains `>= +0.08`.
   - `MIXED_MODERATE` → `k=2–4` beats both `Pinned-Upgraded-1Pass` and `k=1` on `min(OOD, P5)`.
3. **H3 (Single-Default Robustness):** Without any model-specific tuning, **`DynamicDepthRouter-Margin` (`k=4`)** and **`JointTapGate-k2`** both achieve **`min(OOD, P5) >= 0.90`** across all clean write bands (`early_mid`, `late_mid`, `deep_late`) using the exact same `content_mask + ABTT-3` + `jl64_fp16` pipeline.
4. **H4 (Strict Causal & Runtime Contract):** `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `disjoint_cal_audit.all_clean == True` (`48` null-alias pairs), `nan_grad_skips == 0`, and live KV-cache (`use_cache=True`) decision parity **`1.000`** (`24/24` prefill/decode).

**Failure modes that would refute transfer (report honestly if observed):**
- `DynamicDepthRouter-Margin` (`k=4`) or `JointTapGate-k2` drops below `0.85` `min(OOD, P5)` at any healthy write band (`IN_EM > 0.20`).
- Late-layer `s_key` degradation is *not* predicted by `r_eff` / `Aniso` / `LocAcc` (i.e., Phase 1 misses a new failure mode unique to hybrid sliding-window + full-attention architectures).
- Causal parity or KV-cache latch breaks on hybrid attention layers.

---

## 4. Execution Handover (Step-by-Step)

### Step 0 — Preflight Compatibility Check (5 min)
Before launching Phase 1, run a quick load + inspection snippet on `microsoft/Aion-1.0-Instruct-2.3B`:
1. Confirm it loads cleanly with the installed `transformers` version (`AutoModelForCausalLM`, `AutoTokenizer`, `trust_remote_code` only if required — inspect model card first).
2. Inspect:
   - `get_transformer_layers(model)` returns 28 layers.
   - `get_mlp_u_hook_module(layer)` matches the MLP input module.
   - `config` layer attention pattern (record which layer indices are sliding-window vs. full-attention!).
   - Tokenizer special tokens (`bos_token_id`, `eos_token_id`, `pad_token_id`) and verify `build_content_token_mask` strips `"Question:"` and `"\nAnswer:"` cleanly on 3 sample `wrap_qa` prompts.
3. Verify `LastTokenAttnExtractor` works on both a **sliding-window** layer and a **full-attention** layer (if `sdpa` hides weights, it already computes post-RoPE GQA weights directly — verify shapes `[B, H_q, T]` and no NaNs).
4. **Compatibility patch if needed:** Keep any model-support fix minimal and unit-tested (`tests/test_tap_gate.py`).

### Step 1 — Run Phase 1 Frozen Atlas (Zero Training)
Check GPU 1 is free first (never touch GPU 0 display GPU or other sessions' queue tasks):
```bash
# Run from repo/worktree root:
HIP_VISIBLE_DEVICES=1 PYTHONPATH=. .venv-rocm/bin/python scripts/run_exp21_phase1_atlas.py \
  --models microsoft/Aion-1.0-Instruct-2.3B \
  --dtype float16 \
  --device cuda \
  --attn-impl sdpa \
  --batch-fixed 16 \
  --seed 7 \
  --out-dir reports/exp25
```
*(Fallback if `gfx1030` `fp16` hits a kernel/NaN error: switch to `--device cpu --dtype float32 --attn-impl eager`. Never use `bfloat16` on `gfx1030`.)*

**Gate before Step 2:**
- Verify `bad_finite == 0` in `reports/exp25/exp21_phase1_atlas_aion_1p0_instruct_2p3b.json`.
- Generate a short Phase 1 prediction memo (`reports/exp25/phase1_prediction_memo.md`) **recording the predicted §1.3 regime and expected `l_key` / `l_rel` layer ranges (plus sliding-window vs. full-attention differences) BEFORE running Phase 2**.

### Step 2 — Run Phase 2 Transfer Validation (1 Seed Fast Pass First)
Run `early_mid`, `late_mid`, `deep_late` with seed `7` and skip unrelated `exp21` ablations if desired (or keep defaults for full parity):
```bash
HIP_VISIBLE_DEVICES=1 PYTHONPATH=. .venv-rocm/bin/python scripts/run_exp21_phase2_tap_gates.py \
  --models microsoft/Aion-1.0-Instruct-2.3B \
  --bands early_mid late_mid deep_late \
  --seeds 7 \
  --cache-dir /mnt/storage/tadej/reasoning-core-cache/exp25 \
  --out-dir reports/exp25 \
  --dtype float16 \
  --device cuda \
  --attn-impl sdpa \
  --no-sliding \
  --no-cross-schema \
  --n-boot 10000
```
*(Check `--help` / existing code for any hardcoded model-tag assumptions in `run_exp21_phase2_tap_gates.py`. If `gfx1030` `fp16` fails in `model.generate` or violates `restore_diff == 0.0`, document it and retry the failing band on `--device cpu --dtype float32` or NVIDIA CUDA.)*

**Important small addition for H3:** If `JointTapGate-k2` is currently only evaluated on `late_mid_s7` in `run_exp21_phase2_tap_gates.py`, confirm whether it also runs on `early_mid` and `deep_late` (or explicitly note if only `late_mid_s7` was run).

### Step 3 — Verification, Report & Red-Team Audit
1. Check all invariants on the output JSON:
   - `bad_finite == 0` (or honestly isolate any collapsed band with `IN_EM == 0.0`)
   - `disjoint_cal_audit.all_clean == True`
   - `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`
   - `nan_grad_skips == 0`
   - Live KV-cache parity `1.000` (`24/24` prefill/decode)
2. Compare Phase 2 actuals directly against `reports/exp25/phase1_prediction_memo.md` (**H1–H4 pass/fail table**).
3. Produce a compact figure comparing `Aion-1.0-Instruct-2.3B` layerwise `r_eff`, `LocAcc`, `ABTT-3+cm`, and `ent_mean` (highlighting the 7 full-attention layers vs. 21 sliding-window layers!) alongside the Phase 2 `k=1` vs. `k=2` vs. `k=4` vs. `Pinned-Upgraded-1Pass` bars.
4. Write `docs/17_lab_report_10_exp25_transfer_validation.md` and update §6 of [12_FUTURE_RESEARCH_DIRECTIONS.md](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/docs/12_FUTURE_RESEARCH_DIRECTIONS.md).
5. Run a quick **Neon (`Gemini Neon (High)`)** red-team check on methodology, pre-registered prediction honesty, and numbers before marking `exp25` complete.

---

## 5. Hardware & Hygiene Guardrails
- **Display GPU 0:** Never run compute on GPU 0; always set `HIP_VISIBLE_DEVICES=1`.
- **ROCm `gfx1030`:** Never use `bfloat16`; use `float16` on GPU 1 or `float32` on CPU.
- **Large caches:** Store cartridges/weights cache under `/mnt/storage/tadej/reasoning-core-cache/exp25/`, never inside the repo.
- **Shared machine:** Never disturb other sessions' GPU queue tasks or GCP VMs; never run `ccbg gcp clean`.
- **Tests:** Run CPU-only unit tests before/after any `ccbg/` edit:
  ```bash
  HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv-rocm/bin/pytest -q tests/test_tap_gate.py
  ```

---

## 6. Optional Stretch Items (Keep Separate from Core `exp25`)
Do **not** block core `exp25` on these, but if time permits:
1. **Repeat `exp25` on `Nanbeige/Nanbeige4.3-3B`** (looped transformer, Dec 2026) to test depth-reused layer hooking.
2. **Unblock `exp21` Track 3B (`K=6` overlapping schema):** Pass disjoint `CAL` prompts into `cal_pos_prompts_for_tau` in `fit_shard_ingress_gate` ([sharding.py](file:///home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths/ccbg/sharding.py#L514-L529)) and stratify eval across `rel_first` and `ent_first` templates.
3. **Close `exp21` hardware exclusions** (`Qwen2.5-1.5B` Phase 2 and `Qwen2.5-3B` `deep_late_s7`) if a non-`gfx1030` GPU is available.
