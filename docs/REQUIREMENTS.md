# CCBG Design Requirements

Concise record of the user's core architectural requirements, anchored to the prior conversations that established them. Use this file as the acceptance filter when designing new experiments or pruning design variables.

## Core Requirements

1. **No $O(N_{\text{ent}})$ entity-key index (or keep it aggressively sublinear / tiny).**
   - *Why:* An entity-key index (`K_train`) grows linearly with the number of stored entities and overtakes the rank-$r$ adapter weights.
   - *Origin:* [21611191](conversation://21611191-57ba-4b08-ac18-744fedcf296d) (2026-12-29): *"Linearly growing `K_train` footprint overtakes the adapter weights. The LoRA weights scale with rank `r`, but the entity key index scales with `N_ent`."* → sparked `exp22` OOD-silence / index-free provenance (`K_train = None`, `0 KB`).
   - *Implication:* Prefer `0 KB` index-free provenance (cartridge stays silent on OOD entities) if it matches key-backed accuracy on unseen aliases, multi-fact streams, and sharding; otherwise quantify the exact gap vs. a compact compressed index (`simhash_1layer_256bit`, `jl64`). Do **not** assume raw `fp16` `K_train` scales.

2. **Normal fluent LLM behavior — not a single-question QA wrapper.**
   - *Why:* The model must stay usable as an ordinary causal LM, combining stored facts directly inside the token stream without short-circuiting or assuming every prompt is a single `"Question: ... \nAnswer:"` query.
   - *Origin:* [497ce7c6](conversation://497ce7c6-2441-40f7-ad9c-5e9bfc596458) (2026-12-27): *"solve Abstention and at the same time have the entire thing work as a normal LLM without short circuiting — would moving gates closer inside help?"* and [de9cb5ac](conversation://de9cb5ac-10e2-4862-90c6-9091fae37655) (2026-12-29): *"I want to still use the entire thing as a fluent LLM without weird assumptions that a prompt is a single question only."*
   - *Implication:*
     - Gating must run **strictly causally per token** inside the forward pass (no prefill-only single-question latch, no QA-wrapper stripping, no delimiter-based `clause_window` as the final architecture).
     - Evaluation must measure **fluent prose preservation** (`ΔKL_prose`, `PPL` ratio) and **in-stream multi-fact composition** (multiple facts/entities combined in natural prose without external single-question wrappers), not only isolated QA exact match.

3. **Relation-gate invariance to entity and paraphrase noise (why S-LDA exists).**
   - *Why:* Standard linear ingress probes confuse entity identity and prompt phrasing with relation identity, causing false triggers on fluent prose and misses on unseen paraphrases.
   - *Origin:* [de9cb5ac](conversation://de9cb5ac-10e2-4862-90c6-9091fae37655) (2026-12-29, commit `b289a45`): within-relation whitened Shrinkage-LDA (`fit_slda_preband_ingress_gate` in `ccbg/gates/ingress.py`) was introduced as a closed-form linear transform + prototype matcher to cancel entity/paraphrase noise while preserving relation identity.
   - *Implication:* Any replacement or variant of `g_rel` must be evaluated on **cross-template/paraphrase robustness** and **fluent prose false-trigger rate** — and if S-LDA is kept, its whitener footprint (`~1.64 MB`) should be compressed or bounded rather than growing unboundedly.

## Converged Design Variables (What Remains Open)

Settled baselines (do not re-litigate without new evidence):
- Parallel, zero-mutation SwiGLU **`gate_up_down`** hooks (`restore_diff == 0.0`).
- `canonical` training baseline (`ccbg/recipes.py`: `exp22_4f_revkl`, 4 disjoint frames, `lr=2.5e-3`, `null_act_weight=0.0`).
- 1-pass **`LocalMidBandEgress`** over 2-pass as default egress.
- Non-terminating **Scoped Memory-Bus** (`HIT / MISS / BYPASS`, Option D default); hard abort, silent `γ←0` (Option B), mean-diff `v_abstain` steering (Option C), and additive weight merging are rejected.

The **4 open design variables** to converge experimentally:
1. **In-stream relation gate (`g_rel`):** `causal_multiscale` S-LDA (incl. low-rank/compressed whitener) vs. plain linear `PreBandIngressGate`.
2. **Entity-provenance mechanism:** `0 KB` OOD-silent cartridge (`exp22_4f_revkl`) vs. compact compressed early-layer key bank (`simhash_1layer_256bit` / `jl64`, with pos-0 sink excluded).
3. **Write band (`L_write`):** `early_mid` vs. `late_mid`.
4. **Multi-fact composition:** inline per-token gating within one forward pass vs. `CoreQueryDecomposer` + Memory-Bus fallback for hard multi-hop.

## Explicit Non-Goals / Rejected Shortcuts
- Prefill-only single-question latches or `"Question:"`/`"\nAnswer:"` wrapper stripping as the target architecture.
- Reporting `K_train` comparator numbers that include position-0 attention sinks or QA wrappers (see the `exp22_4frame_qwen15b.json` comparator bug in `scripts/run_exp22_ood_silence.py:863-965`).
- Silently degrading the Core model's fluent prose quality to win isolated QA benchmarks.
