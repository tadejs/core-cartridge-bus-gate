# Experiment 28 Handover — Cross-Model Transfer v3 & Cross-Model Lego Backplane

**Track:** [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §5 (Track 5 continuation: Phases 0–2 upgraded to v3, plus Phase 3 Cross-Model Lego Backplane)  
**Date:** 2026-12-31  
**Status:** Ready to execute (handover specification; zero `exp28` runs executed yet)  
**Numbering note:** `exp24`–`exp27` are already allocated (`exp24` cross-model transfer v2.1, `exp25` Aion-2.3B transfer validation, `exp26` LatentPort/LPTune, `exp27` Base→Instruct grafting). Treat `exp28` as provisional — run `ls -1 scripts/run_exp*.py` before creating new scripts.

---

## 1. Current Baseline State (`exp24` v2.1)

Cross-model and cross-tokenizer cartridge transfer is validated and audited across **4 model pairs (`9/9` runs, `0` failures, `0` NaN grad skips, `max_abs_restore_diff == 0.0`)** in [16_lab_report_10_cross_model_transfer.md](16_lab_report_10_cross_model_transfer.md) (design spec: [exp24_cross_model_transfer_design.md](exp24_cross_model_transfer_design.md); figure: [exp24_cross_model_transfer.png](../reports/figures/exp24_cross_model_transfer.png)).

### Existing Code, Tests & Cached Artifacts
- [ccbg/sidecar.py](../ccbg/sidecar.py): `UniversalHybridSidecar` (`[h_sem(l_pre), phi_lex(x_{<=t})]` → SwiGLU `d_cart=256` → final pre-norm residual), `mount_hybrid_sidecar(..., mask_pos0=True)`, `measure_hybrid_restore_diff`, `cache_hybrid_training_states`, `train_hybrid_sidecar`.
- [ccbg/alignment.py](../ccbg/alignment.py): `build_cal_align_passages`, `collect_word_boundary_activations`, `intersect_aligned_activations`, `AlignedIngressGate`, `calibrate_threshold_zero_fact`, `fit_unembedding_alignment`, `project_wdown_woodbury_logit`, `transfer_hybrid_sidecar`.
- [scripts/run_exp24_cross_model_transfer.py](../scripts/run_exp24_cross_model_transfer.py): End-to-end `--mode hybrid` runner (`--hybrid-steps 700 --snap-steps 5 15 30 50 --snap-lr 1.5e-2 --tgt-attn-impl auto` → `sdpa` for `float16`).
- [tests/test_cross_model_transfer.py](../tests/test_cross_model_transfer.py): `10/10` CPU unit tests passing (incl. `mask_pos0=True/False`).
- Clean v2.1 disk cache at `/mnt/storage/tadej/reasoning-core-cache/exp24/`:
  - `hybrid_v1_*_st700_canonical_s{7,42,101}.pt` (source hybrid sidecars for `Qwen2.5-0.5B` and `1.5B`)
  - `wb_v3_*_float32_*.pt` (`0.5B`, `1.5B`, `Llama-3.2-1B`, `SmolLM2-1.7B`) and `wb_v3_*_sdpa_*.pt` (`Qwen2.5-3B` `float16/sdpa`).

### Verified `exp24` v2.1 Metrics (Baseline to Beat)

| Pair (`n` seeds) | Stage 2A `Pool5 AUROC` (`In-Pass` / `Prose Blk`) | Stage 2B 0-Shot Best `MCQ` (`EM`, `bits`, `PPLx_g`) | Stage 2C `K=50` `W_down` Snap `EM` (`G EM`, `MCQ`, `PPLx_g`) | Speedup vs 700-step Oracle | ΔEM vs Matched Scratch |
|---|---|---|---|---|---|
| `Qwen2.5-0.5B → 1.5B` (`n=3`) | `0.9247 ± 0.0073` (`0.9926` / `1.0000`) | `0.3898` (`0.1194`, `+5.57b`, `1.0003`) | **`0.9162 ± 0.0034`** (`0.9074`, `0.9190`, `1.0007`) | `12.1×` (`6.45s` vs `78.14s`) | `+0.7273` (`p=0.0`) |
| `Qwen2.5-0.5B → 3B` (`n=2`, `fp16/sdpa`) | `0.9467 ± 0.0130` (`0.9958` / `1.0000`) | `0.3875` (`0.0590`, `+8.52b`, `0.9997`) | **`0.8514 ± 0.0014`** (`0.8465`, `0.8791`, `1.0005`) | `11.5×` (`9.06s` vs `79.86s`) | `+0.7729` (`p=0.0`) |
| `Qwen2.5-1.5B → Llama-3.2-1B` (`n=2`, x-tok `108,580`) | `0.9448` (`0.9986` / `1.0000`) | `0.5202` (`0.1945` / `0.2348` unemb, `+6.57b`, `1.0153`) | **`0.9362 ± 0.0070`** (`0.9347`, `0.9201`, `1.0244`) | `11.2×` (`6.04s` vs `68.34s`) | `+0.6375` (`p=0.0`) |
| `Qwen2.5-1.5B → SmolLM2-1.7B` (`n=2`, x-tok `38,925`) | `0.9622 ± 0.0008` (`1.0000` / `1.0000`) | `0.3841` (`0.0680`, `+5.59b`, `1.0105`) | **`0.8548 ± 0.0077`** (`0.8548`, `0.8729`, `1.0047`) | `11.6×` (`3.98s` vs `28.28s`) | `+0.7146` (`p=0.0`) |

### Open Bottlenecks left by `exp24` v2.1
1. **Zero-shot EM gap (`0.0590–0.2348`):** Pre-RMSNorm residual injection passes through each target model's nonlinear final `RMSNorm` (`W_U @ RMSNorm(h + Δh)`), distorting output scale and capping 0-shot verbatim EM despite strong `0.38–0.52` MCQ.
2. **Surface-lexical (`phi_lex`) alias ceiling:** `WIKI_ALIAS` `alias_em` sits at `0.3854–0.5000` (`K=50`) because `phi_lex` only hashes exact token/prefix/tail character n-grams.
3. **Cross-model `l_key=1` key-bank transfer near chance (`0.5106–0.5610`):** Rare entity hash directions lie outside generic prose linear alignment subspaces.
4. **No persistent alignment profile or `.ccbg` bundle:** Alignments are recomputed per run instead of saved as `profiles/<model_id>/plato_key.pt`, and source sidecar + anchor manifest are not packaged as a portable bundle.
5. **Scale & multi-cartridge composition untested cross-model:** `exp24` only tested `N=360` facts and single-cartridge transfer; Track 5 Phase 3 cross-model Lego composition (`Cartridge A` compiled on `0.5B` rotated onto `1.5B` composing multi-hop with native `Cartridge B` on `1.5B`) is unbuilt.

---

## 2. Workstream A — v3 Transfer Upgrades

### A1. Post-RMSNorm / Logit-Space Write
Move sidecar output injection downstream of the target model's final `RMSNorm`:
- **Option 1 (post-RMSNorm residual):** `logits = W_U @ (RMSNorm(h) + gamma * g * delta_h)` (preserves linear `W_U` transfer with zero RMSNorm distortion).
- **Option 2 (additive logit delta):** `logits = z + gamma * g * (W_U_shared @ delta_h)` (directly decouples target unembedding scale; exact cross-tokenizer transport over shared tokens `S`).
- **Required invariants:** Keep `mask_pos0=True` (prevents `t=0` attention-sink quadratic SwiGLU explosion; see lab report §4.3), `0%` base attention modified, and `max_abs_restore_diff == 0.0`.
- **Wall-cost bonus:** Eliminates Woodbury solve overhead (`102.23s` on `1.5B → Llama-3.2-1B` in v2.1) when using direct unembedding ridge or shared-token logit delta.

### A2. Model-Invariant Semantic + Lexical Key (`e_shared(x) + phi_lex(x)`)
Decouple the **sidecar key** from host-specific `h_sem` noise:
- Keep host `h_sem(l_pre)` dedicated strictly to the transferred `PreBandIngressGate` (`pool5_auroc = 0.925–0.962`, `prose_block = 1.0000`).
- Inside the sidecar key path, replace or augment host `h_sem` with a tiny frozen, model-agnostic encoder `e_shared(x)` (~15–22M params, e.g., `sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-micro-v2`) concatenated with `phi_lex(x)`.
- **Consequences:**
  1. Hidden sidecar activations `a(x) = SiLU(W_gate [e_shared; phi_lex]) ⊙ (W_up [e_shared; phi_lex])` are **100% invariant** across target models and tokenizers (zero `R_in` noise).
  2. Semantic similarity across aliases/paraphrases directly addresses the `0.3854–0.5000` `WIKI_ALIAS` ceiling.
  3. Entity key bank (`e_shared` embeddings of mounted entities) becomes directly portable across models without `l_key=1` linear rotation.
- **Latency check:** Log extra inference cost of `e_shared(x)` (should run once per prompt/clause, not per decode token when cached at prefill).

### A3. Self-Contained `.ccbg` Bundle, `ModelProfile` v2 & 2-Tier Mount
- Persist reusable target alignment artifacts in `profiles/<model_id>/plato_key.pt` (as originally planned in Track 5 Phase 1).
- Define a single portable `.ccbg` bundle containing:
  1. Sidecar weights (`~2.5–3 MB` in `fp16`),
  2. Zstd-compressed anchor manifest (`~20–50 KB` for `N=360`; `~0.5–1.5 MB` for `N=16K`),
  3. Source `PreBandIngressGate` + `e_shared` entity key metadata + canonical recipe provenance (`ccbg.recipes`).
- Support **two mount tiers**:
  - **Tier 0 (0s, 0-shot):** Instant gate + post-RMSNorm/logit-space readout (zero target facts, zero target steps).
  - **Tier 1 (2–5s JIT Mount):** One **inference-only** forward pass on target LLM (zero backprop through target LLM → scales cleanly to `7B+` targets) + convex `W_down` solve from the anchor manifest.
- Optional scale bridge: test `N=3,072` (pairs directly with [exp31_capacity_ceiling_sharded_scale_handover.md](exp31_capacity_ceiling_sharded_scale_handover.md) Part C).

---

## 3. Workstream B — Track 5 Phase 3: Cross-Model Lego Backplane (`ccbg/backplane.py`)

Implement `ccbg/backplane.py` + `scripts/run_exp28_lego_backplane.py` (check next free `expNN` ID first) to validate **zero-joint-training, zero-weight-merge** cross-model composition:
1. Compile **Cartridge A** (`Cities → Leagues`, e.g., `Varia → Boreal`) on `Qwen/Qwen2.5-0.5B-Instruct`.
2. Compile **Cartridge B** (`Leagues → Currencies`, e.g., `Boreal → silver coins`) independently on `Qwen/Qwen2.5-1.5B-Instruct`.
3. Transfer Cartridge A onto `Qwen2.5-1.5B` (using v2.1 or v3 Tier 0/1) and mount both alongside `M-2` distractor cartridges (`M ∈ {4, 8, 16}`).
4. Route per token via stacked ingress matrix `G ∈ ℝ^{M × d}` at `l_pre`: `s = G h^(l_pre) + b`. If `max_k s_k < τ_g`, emit `BYPASS` (`γ_k = 0 ∀k`); else activate only `k* = argmax_k s_k` (`γ_{k*} = 1`, all others `0`). Combine with egress verification (`HIT / MISS / BYPASS`). Reuse decoupled tap-gate helpers from [ccbg/tap_gate.py](../ccbg/tap_gate.py) and [ccbg/sharding.py](../ccbg/sharding.py) where helpful.
5. Evaluate 2-hop queries (*"What coins does Varia use?"*), bidirectional counterfactual flips, and unstored-attribute `MISS` without aborting valid parts of a multi-part turn.

*(Keep Track 5 Phase 4 — single-token **Latent Recirculation Bus** — as a separate stretch item; do not block Workstreams A or B on it.)*

---

## 4. Pre-Registered Hypotheses & Falsifiers

| Hypothesis | Pass Target | Falsifier |
|---|---|---|
| **H1 (Post-RMSNorm / Logit-Space 0-Shot)** | Same-tokenizer `0.5B → 1.5B` 0-shot `EM >= 0.70` (up from `0.1194`) and cross-tokenizer `1.5B → Llama-3.2-1B` 0-shot `EM >= 0.45` (up from `0.2348`), with gated `PPLx_g <= 1.05`, `restore_diff == 0.0`. | `0.5B → 1.5B` 0-shot `EM < 0.40` (means bottleneck is upstream of RMSNorm, not RMSNorm distortion). |
| **H2 (Model-Invariant Semantic Key)** | `WIKI_ALIAS` `alias_em >= 0.65` (up from `0.3854–0.5000`) and cross-model entity OOD `AUROC >= 0.92` (up from `0.5106–0.5610`), with primary `eval_em` dropping by `<= 0.03`. | `alias_em < 0.52` OR entity OOD `AUROC < 0.80`. |
| **H3 (Cross-Model Lego Backplane)** | Multi-hop bidirectional flip `>= 0.80`, cross-cartridge bleed `== 0.0%` at `M = 16`, OOD abstention `== 1.000`. | Any bleed `> 1.0%` at `M = 16` or multi-hop flip `< 0.60`. |

**Mandatory controls & statistics:** Matched v2.1 pre-norm baseline in the same script, `bare_target`, `random_rotation`, `wrong_layer`, `>= 2–3` seeds (`7, 42, 101` on `0.5B → 1.5B`), exact two-sided McNemar tests, entity-clustered bootstrap 95% CIs, strict `audit_four_frame_disjointness` + `audit_alignment_disjointness`, and `ccbg recipe diff`.

---

## 5. Execution Checklist & Hardware Guardrails

1. **Before coding:** Run `python3 -m ccbg status` and `ls -1 scripts/run_exp*.py`. Design spec & red-team audit first (`.agents/skills/ccbg-experiment-protocol/SKILL.md`).
2. **Unit tests (CPU, fast):** Extend or mirror [tests/test_cross_model_transfer.py](../tests/test_cross_model_transfer.py) (incl. post-RMSNorm `mask_pos0=True`, `e_shared` invariance, `.ccbg` roundtrip, and `M`-cartridge `BYPASS`/top-1 exclusivity):
   ```bash
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/pytest -q tests/test_cross_model_transfer.py
   ```
3. **Recipe & smoke checks:**
   ```bash
   python3 -m ccbg recipe diff scripts/run_exp28_*.py
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/run_exp28_*.py --smoke --device cpu
   ```
4. **GPU 1 serialization (ROCm `RX 6800 XT`, 17.16 GB):**
   - Never touch display GPU 0; never use `bfloat16` on ROCm `gfx1030`.
   - Use `float32` + `eager` for `<= 1.7B`; `float16` + `sdpa` for `Qwen2.5-3B` (eager `float16` left-padded batching triggers NaN logits on `gfx1030`).
   - Verify free VRAM `>= 15.5 GB`, serialize via `python3 -m ccbg queue add --label exp28-... -- env PYTHONPATH=. .venv/bin/python -u ...`, and wait with one blocking `python3 -m ccbg queue wait <id>`.
   - Run individual sweep runs in Gemini Helium subagents (`TypeName="self"`, `Model="Gemini Helium (Medium)"`) if continuing that preference.
   - Never touch other sessions' `pueue` jobs, dirty files, or `ccbg gcp clean`.
