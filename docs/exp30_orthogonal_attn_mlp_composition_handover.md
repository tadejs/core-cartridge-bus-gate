# Experiment 30 Handover — Orthogonal Adapter Composition (`Δ_Attn ⊥ Δ_MLP`)

**Track:** [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §7 (Track 7 — Orthogonal Adapter Composition: Attention-Behavior ⊕ MLP-Fact Grafting, `Caveling-2-Mini` duality)  
**Date:** 2026-12-31  
**Status:** Ready to execute (handover specification; zero `exp30` runs executed yet)  
**Numbering note:** `exp24`–`exp27` are already allocated (`exp24` cross-model transfer, `exp25` Aion-2.3B, `exp26` LatentPort/LPTune, `exp27` Base→Instruct grafting). Treat `exp30` as provisional — run `ls -1 scripts/run_exp*.py` before creating new scripts.

---

## 1. Motivation & Contrast with ADR-001

- **External evidence (`caveman-so/caveling-2-mini-GSQ-RCO-GGUF`):** Editing only Attention tensors (`2.4%` of parameters) on `Inkling-2-Mini` cut reasoning tokens by `42.6%` (`1.68×` TTFA) while preserving `101.0%` benchmark accuracy and leaving all MLP/MoE expert tensors byte-identical.
- **CCBG contrast ([ARCHITECTURAL_DECISIONS.md](ARCHITECTURAL_DECISIONS.md) ADR-001):** Additive **MLP + MLP** cartridge merging (`W + ΔW_A + ΔW_B`) failed catastrophically (`EM = 0.006–0.028`).
- **Untested duality hypothesis:** CCBG assumes **Attention = reasoning/control Core** (`0%` attention modified) and **MLP = factual Cartridge**. Simultaneously stacking an independently trained **Attention-only behavioral graft** (`Δ_Attn`) onto a frozen **MLP factual cartridge + Gate** (`Δ_MLP + slda_k32 + simhash_1layer_256bit`) — with **zero Gate recalibration** — has never been tested, nor has the **layer-depth coupling** between all-layer `Δ_Attn` and early Gate taps (`l_key=1`, `l_rel`).

---

## 2. Experimental Design

### Models, Factual Cartridge & Gate Stack
- **Primary model:** `Qwen/Qwen2.5-1.5B-Instruct` (`early_mid` and `late_mid` bands; fast pilot on `Qwen/Qwen2.5-0.5B-Instruct`), seeds `7, 42`.
- **Factual benchmark:** [data/wikidata_exp17_snapshot.json](../data/wikidata_exp17_snapshot.json) (`N=360` facts) + [data/wikidata_exp22_ood_silence_pool.json](../data/wikidata_exp22_ood_silence_pool.json).
- **Frozen factual cartridge:** `canonical` (`exp22_4f_revkl`, `gate_up_down`, `rank=4`, `kl_weight=3.5`, `ood_kl_weight=0.25`, `train_frames=4`; [ccbg/recipes.py](../ccbg/recipes.py)).
- **Frozen Gate stack (NO recalibration after stacking!):**
  - `slda_k32` ingress gate at `l_rel` (prose-calibrated per ADR-002),
  - `simhash_1layer_256bit` key bank at `l_key=1` (`skip_pos0=True` per ADR-003).
  - Verify `max(l_key, l_rel)` explicitly per band (on `early_mid`, `l_key=1` and `l_rel=min(L_write)-1`; on `late_mid`, `l_rel` is deeper — test both so the post-gate split covers shallow and deep taps!).

### Deterministic, Judge-Free Behavioral Task
Use a **deterministic, zero-LLM-judge** behavioral shift strictly disjoint from all Wikidata entities/relations/templates (audit via `audit_zero_overlap`):
- **Recommended target:** Concise / terse-answer or terse-CoT LoRA trained on a small held-out arithmetic / short-reasoning / QA dataset (e.g., concise 1-line final-answer format vs verbose baseline, or stripped boilerplate reasoning).
- **Primary behavioral metric:** Mean output token count reduction (`1 - tok_len_adapted / tok_len_base`, higher = stronger shift) **paired with** retained task accuracy on held-out behavioral eval prompts (so a degenerate adapter emitting empty strings cannot score high!).
- **Secondary style check (optional):** `L_eval` prose fluency (`PPL_ratio`) and format compliance rate (exact regex check).

### Exact Arm Matrix (Matched Parameters & Steps)

| Arm | Trainable Projections | Layer Scope | Purpose |
|---|---|---|---|
| `base_core` | None | — | Bare reference (both factual & behavioral tasks) |
| `fact_only` | Frozen `Δ_MLP_fact` + Gate | `L_write` | Upper bound for `eval_em`, `pool5_auroc`, `ood_key_auroc` |
| `attn_all_solo` / `attn_post_solo` / `mlp_behav_solo` | Behavioral LoRA only | See below | Upper bound (`100%`) for each adapter's behavioral shift |
| **(i) `fact + Δ_Attn_all`** | Attention LoRA (`q, k, v, o_proj`) | All layers `0..L-1` | Tests **depth coupling** with early Gate taps (`l_key=1`, `l_rel`) |
| **(ii) `fact + Δ_Attn_postgate`** | Attention LoRA (`q, k, v, o_proj`) | Strictly `l > max(l_key, l_rel)` | Primary test of **`Δ_Attn ⊥ Δ_MLP` + causal Gate invariance** |
| **(iii) `fact + Δ_MLP_behav`** | **Iso-parameter MLP LoRA** (`gate, up, down_proj`) | Matched to `L_write` (and/or post-gate layers) | Strong matched control (`MLP+MLP` interference baseline) |

**Parameter-matching rule:** Adjust LoRA rank `r` so `n_params(Δ_Attn_all) ≈ n_params(Δ_Attn_postgate) ≈ n_params(Δ_MLP_behav)` within `<= 5%`, and use identical optimizer, LR schedule, steps, batch size, and seeds. Mount behavioral adapters via reversible forward hooks so `max_abs_restore_diff == 0.0`.

*(Check [ccbg/hooks.py](../ccbg/hooks.py) and `scripts/run_exp27_base_instruct_grafting.py` / `ccbg/baselines_adapters.py` for reusable LoRA hook utilities before writing new wrappers.)*

---

## 3. Metrics & Required Invariants

Log on every arm:
1. **Factual retention:** `eval_em` (`rel_first` & `ent_first` separately), `eval_mcq`, `eval_bits_gain`, `alias_em`.
2. **Behavioral shift retention:** `behav_shift_retention = (tok_base - tok_stacked) / max(1e-6, tok_base - tok_solo)`, plus held-out behavioral task accuracy and format compliance.
3. **Zero-recalibration Gate health:** `pool5_auroc`, `ood_key_auroc`, `prose_fpr`, `in_pass_rate`, `old_ret`.
4. **Fluency & Hard Invariants:** `L_ppl_ratio_gated`, `delta_kl_prose_gated`, **`max_abs_causal_gate_diff == 0.0`** (assert that `Δ_Attn_postgate` produces bit-identical `h^(l_key)` and `h^(l_rel)` activations to `fact_only`!), `max_abs_restore_diff == 0.0`, `bad_finite == 0`, `disjoint_audit.all_clean == True`.
5. **Statistics:** Exact two-sided McNemar test (`fact + Δ_Attn_postgate` vs `fact + Δ_MLP_behav` and vs `fact_only`) + entity-clustered bootstrap 95% CIs on AUROC deltas.

---

## 4. Pre-Registered Go / No-Go Gate & Falsifiers

From [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §7:
- **GO (orthogonality confirmed):** `fact + Δ_Attn_postgate` preserves `eval_em` within `<= 0.05` of `fact_only`, retains `>= 80%` of `attn_post_solo` behavioral shift (without dropping behavioral task accuracy by `> 0.05`), keeps `pool5_auroc` / `ood_key_auroc` **bit-invariant (`Δ == 0.0`)**, and beats iso-param `fact + Δ_MLP_behav` by **`>= +0.15`** on `eval_em` or behavioral retention.
- **Falsifier (depth coupling):** `fact + Δ_Attn_all` drops `slda_k32` (`pool5_auroc`) or `simhash` (`ood_key_auroc`) by `>= 0.05` (or breaks `prose_fpr <= 0.02`) → codify the hard architectural rule that behavioral Attention grafts composed with frozen CCBG Gates must remain strictly downstream of `max(l_key, l_rel)`.
- **Falsifier (orthogonality fails):** `fact + Δ_Attn_postgate` degrades `eval_em` by `> 0.15` (comparable to `fact + Δ_MLP_behav`) → Attention-modulated value routing couples too strongly into mid-MLP cartridges for plug-and-play stacking without joint calibration.

---

## 5. Execution Checklist & Hardware Guardrails

1. **Preflight:** Run `python3 -m ccbg status` and `ls -1 scripts/run_exp*.py`. Keep adapter caches under `/mnt/storage/tadej/reasoning-core-cache/exp30/`.
2. **Design & red-team:** Write brief `docs/exp30_design.md` confirming behavioral dataset zero-overlap and exact param counts across all 3 arms (`<= 5%` mismatch).
3. **Unit tests (CPU, fast):** Create `tests/test_exp30_orthogonal_composition.py` verifying:
   - Exact causal Gate invariance (`max_abs_causal_gate_diff == 0.0`) for `Δ_Attn_postgate` on a tiny CausalLM,
   - Zero-mutation unmount (`max_abs_restore_diff == 0.0`) with both `Δ_Attn` and `Δ_MLP_fact` mounted simultaneously,
   - Exact parameter parity (`<= 5%`) across `Δ_Attn_all`, `Δ_Attn_postgate`, and `Δ_MLP_behav`.
   ```bash
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/pytest -q tests/test_exp30_orthogonal_composition.py
   ```
4. **Recipe & smoke checks:**
   ```bash
   python3 -m ccbg recipe diff scripts/run_exp30_orthogonal_composition.py
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/run_exp30_orthogonal_composition.py --smoke --device cpu
   ```
5. **GPU 1 execution (`RX 6800 XT`, 17.16 GB):**
   - Never touch display GPU 0; never use `bfloat16` on ROCm `gfx1030`.
   - Use `float32` + `eager` on `0.5B` and `1.5B` (or `float16` + `sdpa` if VRAM requires).
   - Check free VRAM `>= 15.5 GB`, serialize via `python3 -m ccbg queue add --label exp30-... -- env PYTHONPATH=. .venv/bin/python -u ...`, wait with one blocking `python3 -m ccbg queue wait <id>`.
   - Run individual `(model, seed)` runs in Gemini Helium subagents (`TypeName="self"`, `Model="Gemini Helium (Medium)"`) if preferred. Do not touch other sessions' `pueue` tasks or `ccbg gcp clean`.
